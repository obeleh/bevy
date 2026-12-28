//! Optional direct output for dedicated, unscaled forward cameras.
use crate::{
    core_2d::{AlphaMask2d, Opaque2d, Transparent2d},
    oit::OrderIndependentTransparencySettings,
    prepass::ViewPrepassTextures,
};
use bevy_camera::{
    CameraOutputMode, ClearColorConfig, MainPassResolutionOverride, NormalizedRenderTarget,
};
use bevy_ecs::prelude::*;
use bevy_platform::collections::HashSet;
use bevy_render::{
    camera::ExtractedCamera,
    extract_component::ExtractComponent,
    render_phase::{ViewBinnedRenderPhases, ViewSortedRenderPhases},
    view::{ExtractedView, RetainedViewEntity, ViewTarget},
    RenderApp,
};

/// Opt into rendering directly to a dedicated output when compatible.
///
/// The camera must own its entire target and have no custom passes or
/// post-processing that read the intermediate color, MSAA samples or depth.
/// Use on a forward MSAA camera targeting an image, or a single-sample
/// 2D camera with a UI overlay. Do not combine with camera stacking.
#[derive(Component, Clone, Copy, ExtractComponent)]
#[extract_app(RenderApp)]
pub struct DirectOutput;

/// Volumetric lighting reads the depth after the main pass, so a direct
/// resolve must store it, and blends onto the resolved color.
#[derive(Resource, Default)]
pub struct VolumetricDepthRequired(pub bool);

/// Views with transmissive items this frame. Transmission samples the
/// resolved opaque color, so these views keep the intermediate texture.
#[derive(Resource, Default)]
pub struct TransmissiveViews(pub HashSet<RetainedViewEntity>);

fn compatible(
    world: &World,
    entity: Entity,
    camera: &ExtractedCamera,
    target: &ViewTarget,
) -> bool {
    world.get::<DirectOutput>(entity).is_some()
        && world.get::<MainPassResolutionOverride>(entity).is_none()
        && camera.viewport.is_none()
        && !camera.hdr
        && !matches!(camera.clear_color, ClearColorConfig::None)
        && matches!(
            camera.output_mode,
            CameraOutputMode::Write {
                blend_state: None,
                ..
            }
        )
        && camera.sorted_camera_index_for_target == 0
        && target.out_texture_view_format() == Some(target.main_texture_format())
        && camera.physical_target_size.is_some_and(|s| {
            s.x == target.main_texture().width() && s.y == target.main_texture().height()
        })
}

/// Whether a 3D MSAA view can resolve its main pass straight into the
/// output image and draw its transparent phase in the same pass. Later
/// passes that draw onto the world, such as volumetric fog, must then draw
/// onto the output image.
pub fn resolve_world(
    world: &World,
    entity: Entity,
    camera: &ExtractedCamera,
    target: &ViewTarget,
    view: &ExtractedView,
) -> bool {
    compatible(world, entity, camera, target)
        && matches!(&camera.target, Some(NormalizedRenderTarget::Image(_)))
        && target.sampled_main_texture().is_some()
        && world.get::<ViewPrepassTextures>(entity).is_none()
        && world
            .get::<OrderIndependentTransparencySettings>(entity)
            .is_none()
        && !world
            .get_resource::<TransmissiveViews>()
            .is_some_and(|views| views.0.contains(&view.retained_view_entity))
}

/// Only skip the opaque pass when the 2D phase is empty. Preserve
/// transparent sprites and lines before the UI draws over them.
pub fn direct_ui(
    world: &World,
    entity: Entity,
    camera: &ExtractedCamera,
    target: &ViewTarget,
    view: &ExtractedView,
) -> bool {
    let key = &view.retained_view_entity;
    compatible(world, entity, camera, target)
        && world.get::<bevy_camera::Camera2d>(entity).is_some()
        && target.sampled_main_texture().is_none()
        && world
            .resource::<ViewBinnedRenderPhases<Opaque2d>>()
            .get(key)
            .is_some_and(|p| p.is_empty())
        && world
            .resource::<ViewBinnedRenderPhases<AlphaMask2d>>()
            .get(key)
            .is_some_and(|p| p.is_empty())
        && world
            .resource::<ViewSortedRenderPhases<Transparent2d>>()
            .contains_key(key)
}
