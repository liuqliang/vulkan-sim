#version 460
#extension GL_EXT_ray_tracing : require
layout(location=0) rayPayloadInEXT vec4 payload;
#ifdef RECORD
layout(shaderRecordEXT, std430) buffer Data { layout(offset=12) float value; } rec;
#endif
void main() {
#ifdef RECORD
    payload.y = rec.value;
#else
    payload.x += 1;
#endif
}
