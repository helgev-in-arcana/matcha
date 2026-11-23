use std::{io::Cursor, sync::Arc};

use image::{DynamicImage, ImageFormat, Rgba, RgbaImage};
use matcha_better_tree::{
    env::FrameEnv,
    metrics::Bounds,
    pass::{layout::layout, poll::poll, render::render},
    services::Services,
    tree::Tree,
};
use matcha_better_tree_widgets::{Image, ObjectFit};

fn png(width: u32, height: u32) -> Arc<[u8]> {
    let mut bytes = Cursor::new(Vec::new());
    DynamicImage::from(RgbaImage::from_pixel(
        width,
        height,
        Rgba([128, 64, 32, 128]),
    ))
    .write_to(&mut bytes, ImageFormat::Png)
    .expect("encode fixture");
    bytes.into_inner().into()
}

#[test]
fn fit_uses_assigned_bounds_and_reuses_unchanged_content() {
    let bytes = png(4, 2);
    let mut tree = Tree::new();
    let mut services = Services::new();
    let env = FrameEnv::default();
    let bounds = Bounds {
        x: 8.0,
        y: 8.0,
        z: 0.0,
    };
    let mut frame = |bytes, fit| {
        tree.update(
            &Image::from_bytes(bytes, 4., 2.).fit(fit),
            env,
            &mut services,
        );
        let _ = poll(&mut tree, env, &mut services);
        layout(&mut tree, bounds, env, &mut services);
        render(&mut tree, env, &mut services).expect("valid image scene")
    };

    // Replacing an invalid source on a retained widget must retry decoding.
    assert!(
        frame(Arc::from([0u8]), ObjectFit::Contain).phases[0]
            .objects
            .is_empty()
    );
    for (fit, size, origin) in [
        (ObjectFit::Contain, [8, 4], [0., 2.]),
        (ObjectFit::Fill, [8, 8], [0., 0.]),
        (ObjectFit::Cover, [8, 8], [0., 0.]),
        (ObjectFit::ScaleDown, [4, 2], [2., 3.]),
    ] {
        let scene = frame(bytes.clone(), fit);
        let object = &scene.phases[0].objects[0];
        let descriptor = scene
            .resources
            .texture(object.texture)
            .expect("image texture")
            .descriptor();
        assert_eq!(descriptor.size, render_interface::TextureExtent::Fixed(size));
        assert_eq!(descriptor.format, wgpu::TextureFormat::Rgba8UnormSrgb);
        assert_eq!([object.transform[(0, 3)], object.transform[(1, 3)]], origin);
        assert_eq!(object.transform[(0, 0)], size[0] as f32);
        assert_eq!(object.transform[(1, 1)], size[1] as f32);
        let repeated = frame(bytes.clone(), fit);
        let repeated_object = &repeated.phases[0].objects[0];
        assert_eq!(
            (repeated_object.mesh, repeated_object.texture),
            (object.mesh, object.texture)
        );
    }
    let changed = frame(png(1, 2), ObjectFit::ScaleDown);
    let object = &changed.phases[0].objects[0];
    assert_eq!(
        changed
            .resources
            .texture(object.texture)
            .expect("replacement")
            .descriptor()
            .size,
        render_interface::TextureExtent::Fixed([1, 2])
    );
}
