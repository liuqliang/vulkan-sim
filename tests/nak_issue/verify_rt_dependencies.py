"""Replay slot ownership for one-warp probes against actual collector handoffs."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re


def check_local_aliases(root, issued, ack, stats, first):
    # The event log has resolved per-lane addresses, even for generic pointers.
    # Compare the exact byte range with the last store by the same thread.
    instructions = {uid: (cycle, role) for uid, cycle, _, role, _ in issued}
    stores = {}
    for line in (root / 'events').open():
        f = line.split()
        if f[1] not in ('local_load', 'local_store'):
            continue
        uid = int(f[9])
        cycle, role = instructions[uid]
        assert role in (f[1], f[1].replace('local_', 'generic_'))
        key = (f[0], int(f[7], 16), int(f[8]))
        if f[1] == 'local_store':
            stores[key] = uid
        elif key in stores:
            prior = stores[key]
            assert prior in ack and instructions[prior][0] <= ack[prior] <= cycle, (
                key, prior, ack.get(prior), uid, cycle)
            stats['same_address_lane_reads'] += 1
            first.setdefault('same_address', [prior, ack[prior], uid, cycle, *key])
    assert stats['same_address_lane_reads']


def verify(root, step):
    code, ops, masks = {}, {}, {}
    for line in (root / "mesa/gpgpusimShaders/pipeline_0.native/pipeline.nak").open():
        f = line.split()
        if f[0] == "N":
            ops[int(f[1])*16] = f
            code[int(f[1])*16] = tuple(map(int, f[7:10]))
    collected, done, issued, ack = {}, {}, [], defaultdict(int)
    # A stderr collector line can split a buffered stdout LSU line. Recover
    # the two streams before counting ACKs, including the last sector.
    log = (root / 'render.log').read_text(errors='replace')
    collect = re.compile(r'NAK_COLLECT uid=(\d+) cycle=(\d+) slot=(\d+) kernel=(\d+)\n')
    for m in collect.finditer(log):
        uid, cycle, slot, kernel = map(int, m.groups())
        assert kernel == 1 and uid not in collected
        collected[uid] = (cycle, slot)
    log = collect.sub('', log)
    acknowledgements = re.findall(r'ORDINARY_LSU_ORDER .*cycle=(\d+) phase=ack .*inst=(\d+)', log)
    assert len(acknowledgements) == log.count('phase=ack ') > 0
    for cycle, uid in acknowledgements:
        ack[int(uid)] = max(ack[int(uid)], int(cycle))
    for line in (root / 'issue').open():
        event, *fields = line.split()
        f = dict(pair.split('=', 1) for pair in fields)
        assert int(f['kernel']) == 1
        uid = int(f['uid'])
        if event == 'NAK_COMPLETE':
            assert uid not in done
            done[uid] = int(f['cycle'])
        elif event == 'NAK_ISSUE':
            masks[uid] = f['mask']
            issued.append((uid, int(f['cycle']), int(f['pc'], 16), f['role'], f['op']))
    assert len(issued) == len(done) and set(done) == {row[0] for row in issued}
    slots = {}
    stats = Counter()
    first = {}
    previous = []
    store = None
    for uid, cycle, pc, role, op in issued:
        rd, wr, wait = code[pc]
        assert cycle <= done[uid]
        for i, (producer, until, read) in slots.items():
            if wait & (1 << i) or i in (rd, wr):
                assert cycle >= until, (i, producer, until, uid, cycle)
                if read and cycle < done[producer]:
                    stats['early_reuse'] += 1
                    first.setdefault('early_reuse', [producer, until, uid, cycle, done[producer]])
        if rd >= 0:
            edge, slot = collected.get(uid, (done[uid], rd))
            assert slot == rd and cycle <= edge <= done[uid], (uid, cycle, edge, done[uid])
            stats['read_slots'] += 1
            stats['early_collect'] += edge < done[uid]
            slots[rd] = (uid, edge, True)
        if wr >= 0:
            slots[wr] = (uid, done[uid], False)
            stats['write_slots'] += 1
        previous = [(u, r, old) for u, r, old in previous if done[u] > cycle]
        if role in ('local_load', 'global_load'):
            if previous:
                for u, r, old in previous:
                    assert r == role and masks[uid] == masks[u]
                    a, b = ops[old], ops[pc]
                    assert b[11] == a[11] and a[13] == b[13]
                    assert not set(a[12].split(',')) & set((b[11]+','+b[12]).split(','))
                    def span(f):
                        addr = int(f[14])
                        width = int(f[5].split('.')[-1][1:]) // 8
                        return set(range(addr, addr + width))
                    assert not span(a) & span(b)
                stats[role + '_overlap'] += 1
                u = previous[-1][0]
                first.setdefault(role, [u, uid, cycle, done[u]])
            previous.append((uid, role, pc))
        elif previous:
            assert role == '-', (uid, role, previous)
        if store and cycle < ack[store] and role != '-':
            assert role == 'alu', (store, uid, role)
            stats['before_ack'] += 1
            first.setdefault('before_ack', [store, uid, cycle, ack[store]])
        if role in ('local_store', 'global_store', 'generic_store'):
            store = uid
    stats['sector_acks'] = len(acknowledgements)
    check_local_aliases(root, issued, ack, stats, first)
    assert stats['early_collect'] and stats['write_slots']
    if step >= 6:
        assert stats['local_load_overlap'] and stats['global_load_overlap']
    if step >= 7:
        assert stats['before_ack']
    return {'issued':len(done), 'last_cycle':max(done.values()), 'counts':stats, 'first':first}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path)
    p.add_argument('--step', type=int, choices=[5, 6, 7], required=True)
    args = p.parse_args()
    print(json.dumps(verify(args.out, args.step), indent=2))
