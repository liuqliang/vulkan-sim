#ifndef RTCORE_V05_INSTANCE_ADDRESS_MODEL_H
#define RTCORE_V05_INSTANCE_ADDRESS_MODEL_H
#include <cstdint>
#include <cstddef>
#include <map>

namespace rtcore { namespace v05 { namespace instance_address_model {
// M address virtualization only: the driver retains host-mapped GEN_RT bytes.
// This map relocates byte64 when those bytes enter the GPU RAW read snapshot.
// No descriptors, traversal results, Memory tags or H storage are cached here.
class relocations {
    struct record { uint64_t host_delta, gpu_delta; };
    std::map<uint64_t, record> fields_;
public:
    bool publish(uint64_t instance_gpu, uint64_t instance_host,
                 uint64_t blas_gpu, uint64_t blas_host, uint64_t encoded_delta) {
        if (!instance_gpu || (instance_gpu & 63) || instance_gpu > UINT64_MAX-128 ||
            !blas_gpu || (blas_gpu & 63) || instance_host > UINT64_MAX-128 ||
            encoded_delta != blas_host-instance_host) return false;
        const uint64_t field=instance_gpu+64;
        const record r{encoded_delta,blas_gpu-instance_gpu};
        auto it=fields_.find(field);
        if(it!=fields_.end()) return it->second.host_delta==r.host_delta &&
                                    it->second.gpu_delta==r.gpu_delta;
        fields_.emplace(field,r);return true;
    }
    // Any subrange may be read. Validate all overlapped original bytes before
    // modifying the snapshot; corruption is not hidden by relocation.
    bool normalize(uint64_t address, size_t count, uint8_t *bytes) const {
        if (!bytes || !count || count > UINT64_MAX-address) return false;
        auto first=fields_.lower_bound(address>=7 ? address-7 : 0);
        for(auto it=first;it!=fields_.end() && it->first<address+count;++it)
            for(unsigned i=0;i<8;++i) {
                const uint64_t a=it->first+i;
                if(a>=address && a<address+count &&
                   bytes[a-address]!=uint8_t(it->second.host_delta>>(8*i))) return false;
            }
        for(auto it=first;it!=fields_.end() && it->first<address+count;++it)
            for(unsigned i=0;i<8;++i) {
                const uint64_t a=it->first+i;
                if(a>=address && a<address+count)
                    bytes[a-address]=uint8_t(it->second.gpu_delta>>(8*i));
            }
        return true;
    }
    bool retire_range(uint64_t base,uint64_t size) {
        if(!base || size>UINT64_MAX-base)return false;
        auto it=fields_.lower_bound(base);
        while(it!=fields_.end() && it->first<base+size)it=fields_.erase(it);
        return true;
    }
    size_t size() const { return fields_.size(); }
};
// H address expression: unsigned modular addition preserves the GEN_RT
// relative encoding, including a BLAS located below its Instance leaf.
inline uint64_t blas_address(uint64_t instance_address,const uint8_t *raw) {
    uint64_t delta=0;for(unsigned i=0;i<8;++i)delta|=uint64_t(raw[64+i])<<(8*i);
    return instance_address+delta;
}
}}}
#endif
