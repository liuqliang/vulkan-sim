#include "../src/cuda-sim/sampled_image_access.h"
#include <cassert>
#include <set>

int main() {
    gpu_descriptor::record r;
    r.type = gpu_descriptor::sampled;
    r.width = 9;
    r.height = 5;
    r.row_stride = 192;
    r.offset = 128;
    r.view = {1408, 2, 3, VSIM_VIEW_ARRAY, 0, 2};
    assert(sampled_image::level(r, 2, 1));
    assert(r.width == 2 && r.height == 1 && r.row_stride == 64);
    assert(r.offset == 128+1408+5*192+2*64);
    assert(!sampled_image::level(r, 3, 0));
    assert(!sampled_image::level(r, 0, 2));

    r.width = r.height = 4;
    r.offset = 0;
    r.view = {384, 6, 2, VSIM_VIEW_CUBE | VSIM_MIP_LINEAR, 0, 2};
    r.size = 6*r.view.layer_stride;
    r.sampler = 3; // bilinear for both filters
    std::set<uint64_t> taps;
    auto read = [&](uint64_t address) {
        assert(taps.insert(address).second);
        return sampled_image::color{float(address/384), 0, 0, 1};
    };
    auto c = sampled_image::sample(r, 1, 0, 1, .5f, read);
    assert(taps.size() == 8 && c[0] == 2 && c[3] == 1); // +X / +Z edge
    taps.clear();
    c = sampled_image::sample(r, 1, 1, 1, .5f, read);
    assert(taps.size() == 6 && c[0] == 2 && c[3] == 1); // +X / +Y / +Z corner
}
