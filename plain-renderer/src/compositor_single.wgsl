@group(0) @binding(3) var coverage: texture_2d<f32>;

@fragment fn masked_color(in: VertexOut) -> @location(0) vec4<f32> {
    return object_color(in, mask_at(in.position, 0u));
}
@fragment fn mask(in: VertexOut) -> @location(0) vec4<f32> {
    return mask_color(in, mask_at(in.position, 0u));
}
