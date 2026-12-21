//! Unit tests for `helios-vk-icd::vk13`.

use super::*;

#[test]
fn encode_write_descriptor_sets_sanitizes_ignored_image_info_fields() {
    let garbage_sampler = vk::Sampler::from_raw(0xDEAD_BEEF_1234_5678);
    let garbage_view = vk::ImageView::from_raw(0xCAFE_BABE_8765_4321);
    let img_info = vk::DescriptorImageInfo {
        sampler: garbage_sampler,
        image_view: garbage_view,
        image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
    };
    let writes = [
        vk::WriteDescriptorSet::default()
            .descriptor_type(vk::DescriptorType::SAMPLER)
            .image_info(std::slice::from_ref(&img_info)),
        vk::WriteDescriptorSet::default()
            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
            .image_info(std::slice::from_ref(&img_info)),
        vk::WriteDescriptorSet::default()
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(std::slice::from_ref(&img_info)),
    ];
    let encoded = unsafe { encode_write_descriptor_sets(&writes) };
    assert_eq!(encoded.len(), 3);
    assert_eq!(
        encoded[0].image_infos[0].sampler.raw(),
        garbage_sampler.as_raw()
    );
    assert!(encoded[0].image_infos[0].image_view.is_null());
    assert_eq!(encoded[0].image_infos[0].image_layout, 0);

    assert!(encoded[1].image_infos[0].sampler.is_null());
    assert_eq!(
        encoded[1].image_infos[0].image_view.raw(),
        garbage_view.as_raw()
    );
    assert_eq!(
        encoded[1].image_infos[0].image_layout,
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL.as_raw()
    );

    assert_eq!(
        encoded[2].image_infos[0].sampler.raw(),
        garbage_sampler.as_raw()
    );
    assert_eq!(
        encoded[2].image_infos[0].image_view.raw(),
        garbage_view.as_raw()
    );
}

#[test]
fn expand_descriptor_template_handles_multiple_inline_uniform_blocks() {
    let data: [u8; 24] = [
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24,
    ];
    let tmpl = IcdDescriptorUpdateTemplate {
        entries: vec![
            vk::DescriptorUpdateTemplateEntry {
                dst_binding: 0,
                dst_array_element: 0,
                descriptor_count: 8,
                descriptor_type: vk::DescriptorType::INLINE_UNIFORM_BLOCK,
                offset: 0,
                stride: 0,
            },
            vk::DescriptorUpdateTemplateEntry {
                dst_binding: 1,
                dst_array_element: 4,
                descriptor_count: 12,
                descriptor_type: vk::DescriptorType::INLINE_UNIFORM_BLOCK,
                offset: 12,
                stride: 0,
            },
        ],
        pipeline_bind_point: vk::PipelineBindPoint::GRAPHICS,
        pipeline_layout: vk::PipelineLayout::null(),
        set: 0,
    };
    let mut imgs = Vec::new();
    let mut bufs = Vec::new();
    let mut views = Vec::new();
    let mut inlines = Vec::new();
    let writes = unsafe {
        expand_descriptor_template(
            &tmpl,
            vk::DescriptorSet::from_raw(42),
            data.as_ptr().cast::<c_void>(),
            &mut imgs,
            &mut bufs,
            &mut views,
            &mut inlines,
        )
    };
    let encoded = unsafe { encode_write_descriptor_sets(&writes) };
    assert_eq!(encoded.len(), 2);
    assert_eq!(encoded[0].inline_uniform_block, &data[0..8]);
    assert_eq!(encoded[1].inline_uniform_block, &data[12..24]);
    assert_eq!(encoded[1].dst_array_element, 4);
}

#[test]
fn stage_flags_to_bind_points_emits_both_for_all_and_mixed() {
    let (bps, n) = stage_flags_to_bind_points(vk::ShaderStageFlags::ALL);
    assert_eq!(n, 2);
    assert!(
        bps[..n]
            == [
                vk::PipelineBindPoint::GRAPHICS,
                vk::PipelineBindPoint::COMPUTE
            ]
    );
    let (bps, n) =
        stage_flags_to_bind_points(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::COMPUTE);
    assert_eq!(n, 2);
    assert!(
        bps[..n]
            == [
                vk::PipelineBindPoint::GRAPHICS,
                vk::PipelineBindPoint::COMPUTE
            ]
    );
    let (bps, n) = stage_flags_to_bind_points(vk::ShaderStageFlags::COMPUTE);
    assert_eq!(n, 1);
    assert!(bps[..n] == [vk::PipelineBindPoint::COMPUTE]);
    let (bps, n) = stage_flags_to_bind_points(vk::ShaderStageFlags::FRAGMENT);
    assert_eq!(n, 1);
    assert!(bps[..n] == [vk::PipelineBindPoint::GRAPHICS]);
}
