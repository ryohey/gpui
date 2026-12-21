//! Custom shaders (`gpui::CustomShader`) on Direct3D 11.
//!
//! Each shader's WGSL module is translated to HLSL with Naga and compiled at
//! runtime with `D3DCompile`, the first time a scene draws it. Instances are
//! read from a raw (byte address) buffer, which is how Naga lowers WGSL
//! storage buffers.

use std::{ffi::CString, slice};

use anyhow::{Context as _, Result};
use gpui::{
    CUSTOM_SHADER_FRAGMENT_ENTRY, CUSTOM_SHADER_VERTEX_ENTRY, CustomShaderGlobals, CustomShaderId,
    ErasedCustomShader, PaintShader, validate_custom_shader,
};
use gpui_util::collections::FxHashMap;
use windows::{
    Win32::Graphics::{
        Direct3D::{
            D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP, D3D11_SRV_DIMENSION_BUFFEREX,
            Fxc::{D3DCOMPILE_OPTIMIZATION_LEVEL3, D3DCompile},
            ID3DBlob,
        },
        Direct3D11::{
            D3D11_BIND_SHADER_RESOURCE, D3D11_BUFFER_DESC, D3D11_BUFFEREX_SRV,
            D3D11_BUFFEREX_SRV_FLAG_RAW, D3D11_CPU_ACCESS_WRITE, D3D11_DEPTH_WRITE_MASK_ZERO,
            D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS, D3D11_SHADER_RESOURCE_VIEW_DESC,
            D3D11_SHADER_RESOURCE_VIEW_DESC_0, D3D11_USAGE_DYNAMIC, ID3D11BlendState, ID3D11Buffer,
            ID3D11DepthStencilState, ID3D11Device, ID3D11DeviceContext, ID3D11PixelShader,
            ID3D11ShaderResourceView, ID3D11VertexShader,
        },
        Dxgi::Common::DXGI_FORMAT_R32_TYPELESS,
    },
    core::PCSTR,
};

use super::{
    MAX_INSTANCE_BUFFER_SIZE, create_blend_state, create_constant_buffer,
    create_depth_stencil_state, create_fragment_shader, create_vertex_shader, update_buffer,
};

/// Registers custom shaders read their globals and instances from. GPUI's own
/// shaders use `b0`-`b1` and `t0`-`t3`, which stay bound for later batches.
const GLOBALS_REGISTER: u32 = 2;
const INSTANCES_REGISTER: u32 = 4;

struct CustomShaderPipeline {
    vertex: ID3D11VertexShader,
    fragment: ID3D11PixelShader,
}

/// Instance data in a buffer that shaders read as a `ByteAddressBuffer`.
struct RawBuffer {
    buffer: ID3D11Buffer,
    view: Option<ID3D11ShaderResourceView>,
    capacity: usize,
}

impl RawBuffer {
    fn new(device: &ID3D11Device, capacity: usize) -> Result<Self> {
        let desc = D3D11_BUFFER_DESC {
            ByteWidth: u32::try_from(capacity).context("custom shader buffer overflows u32")?,
            Usage: D3D11_USAGE_DYNAMIC,
            BindFlags: D3D11_BIND_SHADER_RESOURCE.0 as u32,
            CPUAccessFlags: D3D11_CPU_ACCESS_WRITE.0 as u32,
            MiscFlags: D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS.0 as u32,
            StructureByteStride: 0,
        };
        let mut buffer = None;
        // SAFETY: The descriptor is fully initialized and the output pointer is writable.
        unsafe { device.CreateBuffer(&desc, None, Some(&mut buffer)) }?;
        let buffer = buffer.context("creating custom shader buffer")?;
        let view_desc = D3D11_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D11_SRV_DIMENSION_BUFFEREX,
            Anonymous: D3D11_SHADER_RESOURCE_VIEW_DESC_0 {
                BufferEx: D3D11_BUFFEREX_SRV {
                    FirstElement: 0,
                    NumElements: (capacity / 4) as u32,
                    Flags: D3D11_BUFFEREX_SRV_FLAG_RAW.0 as u32,
                },
            },
        };
        let mut view = None;
        // SAFETY: The view describes the whole buffer, which allows raw views.
        unsafe { device.CreateShaderResourceView(&buffer, Some(&view_desc), Some(&mut view)) }?;
        Ok(Self {
            buffer,
            view,
            capacity,
        })
    }
}

pub(super) struct CustomShaders {
    /// `None` marks a shader that failed to compile, so it isn't retried.
    pipelines: FxHashMap<CustomShaderId, Option<CustomShaderPipeline>>,
    globals_buffer: Option<ID3D11Buffer>,
    instances: Option<RawBuffer>,
    blend_state: ID3D11BlendState,
    depth_stencil_state: ID3D11DepthStencilState,
}

impl CustomShaders {
    pub(super) fn new(device: &ID3D11Device) -> Result<Self> {
        Ok(Self {
            pipelines: FxHashMap::default(),
            globals_buffer: create_constant_buffer::<CustomShaderGlobals>(device)?,
            instances: None,
            blend_state: create_blend_state(device)?,
            depth_stencil_state: create_depth_stencil_state(device, D3D11_DEPTH_WRITE_MASK_ZERO)?,
        })
    }

    /// Compiles the custom shaders the scene draws for the first time.
    pub(super) fn prepare(&mut self, device: &ID3D11Device, primitives: &[PaintShader]) {
        for primitive in primitives {
            let id = primitive.shader.id();
            if self.pipelines.contains_key(&id) {
                continue;
            }
            let pipeline = compile(device, &primitive.shader)
                .inspect_err(|error| log::error!("{error:#}"))
                .ok();
            self.pipelines.insert(id, pipeline);
        }
    }

    pub(super) fn draw(
        &mut self,
        device: &ID3D11Device,
        device_context: &ID3D11DeviceContext,
        primitives: &[PaintShader],
        viewport_size: [f32; 2],
    ) -> Result<()> {
        let globals_buffer = self
            .globals_buffer
            .as_ref()
            .context("custom shader globals buffer missing")?;
        update_buffer(
            device_context,
            globals_buffer,
            &[CustomShaderGlobals {
                viewport_size,
                // The blend state blends straight alpha.
                premultiplied_alpha: 0,
                ..Default::default()
            }],
        )?;
        for primitive in primitives {
            let Some(Some(pipeline)) = self.pipelines.get(&primitive.shader.id()) else {
                continue;
            };
            let bytes = &primitive.instances[..];
            if self
                .instances
                .as_ref()
                .is_none_or(|instances| instances.capacity < bytes.len())
            {
                anyhow::ensure!(
                    bytes.len() <= MAX_INSTANCE_BUFFER_SIZE,
                    "custom shader {:?} draws {} bytes of instances, above the maximum of {MAX_INSTANCE_BUFFER_SIZE}",
                    primitive.shader.label(),
                    bytes.len(),
                );
                let capacity = bytes.len().next_power_of_two().max(4096);
                self.instances = Some(RawBuffer::new(device, capacity)?);
            }
            let instances = self
                .instances
                .as_ref()
                .context("custom shader buffer missing")?;
            // Mapping with discard renames the buffer, so earlier draws keep their data.
            update_buffer(device_context, &instances.buffer, bytes)?;
            // SAFETY: The shaders, states and buffers are live objects of this device, bound
            // at the registers the shaders were translated with.
            unsafe {
                device_context.VSSetConstantBuffers(
                    GLOBALS_REGISTER,
                    Some(slice::from_ref(&self.globals_buffer)),
                );
                device_context.PSSetConstantBuffers(
                    GLOBALS_REGISTER,
                    Some(slice::from_ref(&self.globals_buffer)),
                );
                device_context.VSSetShaderResources(
                    INSTANCES_REGISTER,
                    Some(slice::from_ref(&instances.view)),
                );
                device_context.PSSetShaderResources(
                    INSTANCES_REGISTER,
                    Some(slice::from_ref(&instances.view)),
                );
                device_context.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
                device_context.VSSetShader(&pipeline.vertex, None);
                device_context.PSSetShader(&pipeline.fragment, None);
                device_context.OMSetBlendState(&self.blend_state, None, 0xFFFFFFFF);
                device_context.OMSetDepthStencilState(&self.depth_stencil_state, 0);
                device_context.DrawInstanced(4, primitive.instance_count() as u32, 0, 0);
            }
        }
        Ok(())
    }
}

/// Translates a custom shader's WGSL module to HLSL. Returns the source and
/// the names of its vertex and fragment functions.
pub(super) fn translate(shader: &ErasedCustomShader) -> Result<(String, String, String)> {
    use naga::back::hlsl;

    let (module, info) = validate_custom_shader(shader)?;
    let bind_target = |register| hlsl::BindTarget {
        space: 0,
        register,
        binding_array_size: None,
        dynamic_storage_buffer_offsets_index: None,
        restrict_indexing: false,
    };
    let options = hlsl::Options {
        shader_model: hlsl::ShaderModel::V5_0,
        binding_map: [
            (
                naga::ResourceBinding {
                    group: 0,
                    binding: 0,
                },
                bind_target(GLOBALS_REGISTER),
            ),
            (
                naga::ResourceBinding {
                    group: 1,
                    binding: 0,
                },
                bind_target(INSTANCES_REGISTER),
            ),
        ]
        .into_iter()
        .collect(),
        fake_missing_bindings: false,
        zero_initialize_workgroup_memory: false,
        ..Default::default()
    };
    let pipeline_options = hlsl::PipelineOptions {
        entry_point: None,
        multisampled: false,
    };
    let mut source = String::new();
    let reflection = hlsl::Writer::new(&mut source, &options, &pipeline_options)
        .write(&module, &info, None)
        .with_context(|| format!("translating custom shader {:?} to HLSL", shader.label()))?;
    let entry_point_name = |name: &str| -> Result<String> {
        let index = module
            .entry_points
            .iter()
            .position(|entry_point| entry_point.name == name)
            .with_context(|| format!("custom shader has no {name} entry point"))?;
        reflection.entry_point_names[index]
            .clone()
            .with_context(|| format!("translating custom shader entry point {name}"))
    };
    let vertex = entry_point_name(CUSTOM_SHADER_VERTEX_ENTRY)?;
    let fragment = entry_point_name(CUSTOM_SHADER_FRAGMENT_ENTRY)?;
    Ok((source, vertex, fragment))
}

fn compile(device: &ID3D11Device, shader: &ErasedCustomShader) -> Result<CustomShaderPipeline> {
    let (source, vertex, fragment) = translate(shader)?;
    let vertex = compile_hlsl(&source, &vertex, "vs_5_0")
        .with_context(|| format!("compiling custom shader {:?}", shader.label()))?;
    let fragment = compile_hlsl(&source, &fragment, "ps_5_0")
        .with_context(|| format!("compiling custom shader {:?}", shader.label()))?;
    Ok(CustomShaderPipeline {
        vertex: create_vertex_shader(device, &vertex)?,
        fragment: create_fragment_shader(device, &fragment)?,
    })
}

fn compile_hlsl(source: &str, entry_point: &str, target: &str) -> Result<Vec<u8>> {
    let entry_point = CString::new(entry_point)?;
    let target = CString::new(target)?;
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: The source pointer and length describe `source`, the C strings outlive the
    // call, and the output pointers are writable.
    let result = unsafe {
        D3DCompile(
            source.as_ptr().cast(),
            source.len(),
            PCSTR::null(),
            None,
            None,
            PCSTR(entry_point.as_ptr().cast()),
            PCSTR(target.as_ptr().cast()),
            D3DCOMPILE_OPTIMIZATION_LEVEL3,
            0,
            &mut code,
            Some(&mut errors),
        )
    };
    if let Err(error) = result {
        let message = errors.map(|errors| blob_bytes(&errors)).unwrap_or_default();
        anyhow::bail!("{error}: {}", String::from_utf8_lossy(&message));
    }
    Ok(blob_bytes(&code.context("D3DCompile returned no code")?))
}

fn blob_bytes(blob: &ID3DBlob) -> Vec<u8> {
    // SAFETY: The blob owns `GetBufferSize` bytes at `GetBufferPointer` while it lives.
    unsafe {
        slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize()).to_vec()
    }
}
