//! Shader Composer lowering `holo3_world::MaterialGraph` and custom WGSL hooks into
//! clean, WebGPU & WebGL2 compatible WGSL surface evaluation functions.

use core::fmt::Write as _;

use holo3_core::{HoloError, Result};
use holo3_world::{Material, MaterialGraph, ShaderNode};

/// Lowered WGSL surface code produced by [`compose_material_surface_wgsl`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ComposedShader {
    /// Generated WGSL source code defining `evaluate_custom_surface(...)`.
    pub wgsl_snippet: String,
    /// Stable hash-like cache key derived from material structure.
    pub cache_key: u64,
}

/// Compiles a [`MaterialGraph`] or [`Material::custom_wgsl_hook`] into a validated WGSL snippet
/// that can override `albedo`, `roughness`, `metallic`, and `emissive` in the PBR pipeline.
pub fn compose_material_surface_wgsl(material: &Material) -> Result<ComposedShader> {
    if let Some(custom_hook) = &material.custom_wgsl_hook {
        let mut out = String::from("// Custom WGSL surface hook\n");
        out.push_str(custom_hook);
        let key = fnv1a_64(out.as_bytes());
        return Ok(ComposedShader {
            wgsl_snippet: out,
            cache_key: key,
        });
    }

    let Some(graph) = &material.graph else {
        let default_fn = "fn eval_graph_surface(uv: vec2<f32>, world_pos: vec3<f32>, world_normal: vec3<f32>, view_dir: vec3<f32>, time: f32) -> vec4<f32> { return vec4<f32>(0.0); }\n".to_owned();
        let key = fnv1a_64(default_fn.as_bytes());
        return Ok(ComposedShader {
            wgsl_snippet: default_fn,
            cache_key: key,
        });
    };

    let code = lower_graph_to_wgsl(graph)?;
    let key = fnv1a_64(code.as_bytes());
    Ok(ComposedShader {
        wgsl_snippet: code,
        cache_key: key,
    })
}

fn lower_graph_to_wgsl(graph: &MaterialGraph) -> Result<String> {
    let mut body = String::from(
        "struct GraphSurfaceOut {\n    base_color: vec3<f32>,\n    emissive: vec3<f32>,\n    roughness: f32,\n    metallic: f32,\n};\n\n\
         fn eval_graph_surface(uv: vec2<f32>, world_pos: vec3<f32>, world_normal: vec3<f32>, view_dir: vec3<f32>, time: f32, default_albedo: vec3<f32>, default_roughness: f32, default_metallic: f32) -> GraphSurfaceOut {\n",
    );

    let mut is_vec3 = Vec::with_capacity(graph.nodes.len());

    for (idx, node) in graph.nodes.iter().enumerate() {
        let var_name = format!("n_{idx}");
        let (expr, returns_vec3) = match node {
            ShaderNode::Scalar(s) => (format!("vec3<f32>({s:.6})"), true),
            ShaderNode::Vec3([x, y, z]) => (format!("vec3<f32>({x:.6}, {y:.6}, {z:.6})"), true),
            ShaderNode::Vec4([x, y, z, _]) => (format!("vec3<f32>({x:.6}, {y:.6}, {z:.6})"), true),
            ShaderNode::Uv0 => ("vec3<f32>(uv.x, uv.y, 0.0)".to_owned(), true),
            ShaderNode::WorldPosition => ("world_pos".to_owned(), true),
            ShaderNode::WorldNormal => ("world_normal".to_owned(), true),
            ShaderNode::Time => ("vec3<f32>(time)".to_owned(), true),
            ShaderNode::SampleTexture { uv_node, .. } => {
                validate_node_ref(*uv_node, idx)?;
                // Texture binding lowered into standard albedo sampler slot.
                (
                    format!("textureSample(albedo_tex, albedo_sampler, n_{uv_node}.xy).rgb"),
                    true,
                )
            }
            ShaderNode::Add(a, b) => {
                validate_node_ref(*a, idx)?;
                validate_node_ref(*b, idx)?;
                (format!("(n_{a} + n_{b})"), true)
            }
            ShaderNode::Multiply(a, b) => {
                validate_node_ref(*a, idx)?;
                validate_node_ref(*b, idx)?;
                (format!("(n_{a} * n_{b})"), true)
            }
            ShaderNode::Lerp { a, b, t } => {
                validate_node_ref(*a, idx)?;
                validate_node_ref(*b, idx)?;
                validate_node_ref(*t, idx)?;
                (format!("mix(n_{a}, n_{b}, clamp(n_{t}.x, 0.0, 1.0))"), true)
            }
            ShaderNode::Fresnel { power } => (
                format!(
                    "vec3<f32>(pow(clamp(1.0 - max(dot(world_normal, view_dir), 0.0), 0.0, 1.0), {power:.6}))"
                ),
                true,
            ),
            ShaderNode::Sin(input) => {
                validate_node_ref(*input, idx)?;
                (format!("sin(n_{input})"), true)
            }
        };
        is_vec3.push(returns_vec3);
        let _ = writeln!(body, "    let {var_name} = {expr};");
    }

    let base_color_expr = match graph.base_color_output {
        Some(i) => {
            validate_node_ref(i, graph.nodes.len())?;
            format!("n_{i}")
        }
        None => "default_albedo".to_owned(),
    };
    let emissive_expr = match graph.emissive_output {
        Some(i) => {
            validate_node_ref(i, graph.nodes.len())?;
            format!("n_{i}")
        }
        None => "vec3<f32>(0.0)".to_owned(),
    };
    let roughness_expr = match graph.roughness_output {
        Some(i) => {
            validate_node_ref(i, graph.nodes.len())?;
            format!("clamp(n_{i}.x, 0.04, 1.0)")
        }
        None => "default_roughness".to_owned(),
    };
    let metallic_expr = match graph.metallic_output {
        Some(i) => {
            validate_node_ref(i, graph.nodes.len())?;
            format!("clamp(n_{i}.x, 0.0, 1.0)")
        }
        None => "default_metallic".to_owned(),
    };

    let _ = writeln!(
        body,
        "    return GraphSurfaceOut({base_color_expr}, {emissive_expr}, {roughness_expr}, {metallic_expr});\n}}"
    );
    Ok(body)
}

fn validate_node_ref(target: u32, current_idx: usize) -> Result<()> {
    if (target as usize) >= current_idx {
        return Err(HoloError::InvalidParameter {
            name: "MaterialGraph",
            message: format!(
                "shader node reference {target} must point to an earlier node (< {current_idx}) to stay acyclic"
            ),
        });
    }
    Ok(())
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}
