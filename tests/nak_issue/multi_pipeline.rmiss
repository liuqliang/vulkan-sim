#version 460
#extension GL_EXT_ray_tracing : require
layout(location = 0) rayPayloadInEXT float result;
void main() { result = -1.0; }
