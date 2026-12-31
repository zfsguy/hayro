use kurbo::Affine;
use rustc_hash::FxHashMap;
use std::rc::Rc;
use std::sync::Arc;
use vello_cpu::Pixmap;
use vello_cpu::peniko::ImageQuality;

#[derive(Default)]
pub(crate) struct ImageCache {
    images: FxHashMap<ImageKey, Vec<Rc<CachedImage>>>,
    size: usize,
}

impl ImageCache {
    pub(crate) fn get(
        &self,
        key: &ImageKey,
        is_reusable: impl Fn(&ImageLayer) -> bool,
    ) -> Option<Rc<CachedImage>> {
        self.images
            .get(key)?
            .iter()
            .find(|i| is_reusable(&i.color) && i.mask.as_ref().is_none_or(&is_reusable))
            .cloned()
    }

    pub(crate) fn insert(&mut self, key: ImageKey, image: Rc<CachedImage>) {
        let size = image.size();

        if self.size + size > MAX_CACHE_SIZE {
            *self = Self::default();
        }

        self.size += size;
        self.images.entry(key).or_default().push(image);
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct ImageKey {
    pub(crate) image: u128,
    pub(crate) target_size: (u32, u32),
    pub(crate) stencil_color: Option<[u8; 3]>,
    pub(crate) force_interpolation: bool,
    pub(crate) in_type3_glyph: bool,
}

pub(crate) struct CachedImage {
    pub(crate) color: ImageLayer,
    pub(crate) mask: Option<ImageLayer>,
}

impl CachedImage {
    fn size(&self) -> usize {
        self.color.size() + self.mask.as_ref().map_or(0, ImageLayer::size)
    }
}

pub(crate) struct ImageLayer {
    pub(crate) pixmap: Arc<Pixmap>,
    pub(crate) quality: ImageQuality,
    pub(crate) decoded_size: (u32, u32),
    pub(crate) resized_size: Option<(u32, u32)>,
    pub(crate) scale: Affine,
}

impl ImageLayer {
    fn size(&self) -> usize {
        self.pixmap.data_as_u8_slice().len()
    }
}

const MAX_CACHE_SIZE: usize = 128 << 20;

#[cfg(test)]
mod tests {
    use super::{CachedImage, ImageCache, ImageKey, ImageLayer, MAX_CACHE_SIZE};
    use kurbo::Affine;
    use std::rc::Rc;
    use std::sync::Arc;
    use vello_cpu::Pixmap;
    use vello_cpu::peniko::ImageQuality;

    #[test]
    fn size_is_bounded() {
        let mut cache = ImageCache::default();

        for (image, height) in (0..).zip([2048, 2048, 2048, 2048, 2048, 16384, 2048]) {
            let key = ImageKey {
                image,
                target_size: (0, 0),
                stencil_color: None,
                force_interpolation: false,
                in_type3_glyph: false,
            };
            let color = ImageLayer {
                pixmap: Arc::new(Pixmap::new(4096, height)),
                quality: ImageQuality::Low,
                decoded_size: (4096, height as u32),
                resized_size: None,
                scale: Affine::IDENTITY,
            };
            cache.insert(key, Rc::new(CachedImage { color, mask: None }));

            let size = cache
                .images
                .values()
                .flatten()
                .map(|i| i.size())
                .sum::<usize>();
            assert!(cache.get(&key, |_| true).is_some());
            assert!(size <= MAX_CACHE_SIZE || cache.images.len() == 1);
        }
    }
}
