#include "rtcore_v05_instance_address_model.h"
#include <array>
#include <cassert>
#include <cstdio>
using rtcore::v05::instance_address_model::relocations;
static void put64(uint8_t *b,uint64_t x){for(unsigned i=0;i<8;++i)b[i]=uint8_t(x>>(8*i));}
int main(){
    relocations model;
    const std::array<uint64_t,3> gpu{{0xc1062b80,0x1000,0xffffffffffff0000ULL}};
    const std::array<uint64_t,3> host{{0x63572eb23180ULL,0x700000000000ULL,0x10000}};
    const std::array<uint64_t,3> bg{{0xc1031600,0x8000,0xfffffffffffe0000ULL}};
    const std::array<uint64_t,3> bh{{0x63571f956000ULL,0x700000001000ULL,0x8000}};
    for(unsigned n=0;n<3;++n){
        const uint64_t delta=bh[n]-host[n];
        assert(model.publish(gpu[n],host[n],bg[n],bh[n],delta));
        assert(model.publish(gpu[n],host[n],bg[n],bh[n],delta));
        assert(!model.publish(gpu[n],host[n],bg[n]+64,bh[n],delta));
        assert(!model.publish(gpu[n],host[n],bg[n],bh[n],delta+1));
        std::array<uint8_t,128> original;original.fill(0xa5);put64(original.data()+64,delta);
        for(unsigned repeat=0;repeat<3;++repeat){auto raw=original;assert(model.normalize(gpu[n],raw.size(),raw.data()));
            assert(rtcore::v05::instance_address_model::blas_address(gpu[n],raw.data())==bg[n]);
            for(unsigned i=0;i<128;++i)if(i<64||i>=72)assert(raw[i]==original[i]);
        }
        // Byte-at-a-time and arbitrary overlaps exercise partial-sector reads.
        auto fragmented=original;
        for(unsigned i=0;i<128;++i)assert(model.normalize(gpu[n]+i,1,fragmented.data()+i));
        assert(rtcore::v05::instance_address_model::blas_address(gpu[n],fragmented.data())==bg[n]);
        for(unsigned begin=58;begin<73;++begin)for(unsigned len=1;len<17;++len){auto bytes=original;
            assert(model.normalize(gpu[n]+begin,len,bytes.data()+begin));
            for(unsigned i=begin;i<begin+len;++i)assert(bytes[i]==fragmented[i]);
        }
        auto corrupt=original;corrupt[65]^=1;auto before=corrupt;
        assert(!model.normalize(gpu[n],corrupt.size(),corrupt.data())&&corrupt==before);
        assert(model.retire_range(gpu[n],128));auto retired=original;
        assert(model.normalize(gpu[n],retired.size(),retired.data())&&retired==original);
        assert(model.size()==0);
    }
    assert(!model.publish(UINT64_MAX-63,1,0x1000,1,0));
    uint8_t byte=0;assert(!model.normalize(UINT64_MAX,1,&byte));
    assert(!model.retire_range(UINT64_MAX,1));
    puts("INSTANCE_ADDRESS_MODEL_PASS mappings=3 overlaps=720 original_ABI_unchanged=1 corruption_rejected=1 lifecycle=1 H_FF=0");
}
