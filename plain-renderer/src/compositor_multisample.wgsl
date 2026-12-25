@group(0) @binding(3) var coverage: texture_multisampled_2d<f32>;

@fragment fn masked_color(in: VertexOut, @builtin(sample_index) sample: u32) -> @location(0) vec4<f32> {
    return object_color(in, mask_at(in.position, sample));
}
@fragment fn mask(in: VertexOut, @builtin(sample_index) sample: u32) -> @location(0) vec4<f32> {
    return mask_color(in, mask_at(in.position, sample));
}
