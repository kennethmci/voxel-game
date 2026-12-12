// Depth-only shadow prepass for the voxel chunk material.
//
// Bevy renders shadow-map (and depth-prepass) draws through the material's
// `prepass_vertex_shader`. The stock prepass shader expects its own vertex
// attribute locations (UV at 1, normal at 3), but `VoxelLightMaterial::specialize`
// rewrites the vertex buffer layout for every pipeline the material joins, so
// this minimal shader reads ONLY POSITION at location 0 — the one attribute
// guaranteed to agree between the two specializations. Chunk transforms are
// pure translations, so no normals or tangents are needed for depth.

import bevy_pbr::render::mesh_functions::{get_world_from_local, mesh_position_local_to_clip};

struct Vertex {
    @builtin(instance_index) instance_index: u32,
    @location(0) position: vec3<f32>,
};

@vertex
fn vertex(vertex: Vertex) -> @builtin(position) vec4<f32> {
    let world_from_local = get_world_from_local(vertex.instance_index);
    var pos = mesh_position_local_to_clip(
        world_from_local,
        vec4<f32>(vertex.position, 1.0),
    );
@if(UNCLIPPED_DEPTH_ORTHO_EMULATION)
    pos.z = min(pos.z, 1.0);
    return pos;
}
