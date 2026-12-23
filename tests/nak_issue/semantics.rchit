#version 460
#extension GL_EXT_ray_tracing : require
layout(location=0) rayPayloadInEXT vec4 payload;
#ifdef RECORD
layout(shaderRecordEXT, std430) buffer Data { layout(offset=12) float value; } rec;
#endif
#ifdef PROCEDURAL
struct Attribute { vec4 a; vec4 b; };
hitAttributeEXT Attribute attr;
#endif
void main() {
#ifdef PROCEDURAL
    payload.z = rec.value + attr.a.x + 10*attr.a.y + attr.a.z + attr.a.w;
    payload.w = attr.b.x + attr.b.y + attr.b.z + attr.b.w + gl_HitKindEXT;
#elif defined(RECORD)
    payload.z = rec.value;
#elif defined(IDENTITY)
    payload.zw = vec2(gl_InstanceID, gl_InstanceCustomIndexEXT + 100 * gl_PrimitiveID);
#else
    payload.z += 1;
#endif
}
