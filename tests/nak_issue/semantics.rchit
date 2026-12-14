#version 460
#extension GL_EXT_ray_tracing : require
layout(location=0) rayPayloadInEXT vec4 payload;
#ifdef RECORD
layout(shaderRecordEXT, std430) buffer Data { layout(offset=12) float value; } rec;
#endif
void main() {
#ifdef RECORD
    payload.z = rec.value;
#elif defined(IDENTITY)
    payload.zw = vec2(gl_InstanceID, gl_InstanceCustomIndexEXT + 100 * gl_PrimitiveID);
#else
    payload.z += 1;
#endif
}
