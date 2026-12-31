use hayro_interpret::{ImageData, LumaData};
use kurbo::Affine;
use rustc_hash::FxHashMap;
use std::collections::{BTreeMap, hash_map};
use std::hash::Hash;
use std::rc::Rc;
use std::sync::Arc;
use vello_cpu::Pixmap;
use vello_cpu::peniko::ImageQuality;

pub(crate) struct ImageCache {
    decoded: Lru<DecodedKey, DecodedImage>,
    prepared: Lru<PreparedKey, PreparedImage>,
    max_size: usize,
}

impl ImageCache {
    pub(crate) fn new(max_size: usize) -> Self {
        Self {
            decoded: Lru::default(),
            prepared: Lru::default(),
            max_size,
        }
    }

    pub(crate) fn get_decoded(
        &mut self,
        key: &DecodedKey,
        target_size: (u32, u32),
    ) -> Option<Rc<DecodedImage>> {
        self.decoded.get(key, |i| i.is_reusable(target_size))
    }

    pub(crate) fn get_prepared(
        &mut self,
        key: &PreparedKey,
        is_reusable: impl Fn(&ImageLayer) -> bool,
    ) -> Option<Rc<PreparedImage>> {
        self.prepared.get(key, |i| i.layers().all(&is_reusable))
    }

    pub(crate) fn insert_decoded(&mut self, key: DecodedKey, image: Rc<DecodedImage>) {
        let size = image.size();

        if image.has_expected_size() && self.prepared.size + size <= self.max_size {
            self.decoded.insert(key, image, size);
            self.evict();
        }
    }

    pub(crate) fn insert_prepared(&mut self, key: PreparedKey, image: Rc<PreparedImage>) {
        let size = image.size();

        if size <= self.max_size {
            self.prepared.insert(key, image, size);
            self.evict();
        }
    }

    // Decoded images are only needed to prepare another size, so they are evicted first.
    fn evict(&mut self) {
        while self.decoded.size + self.prepared.size > self.max_size {
            if !self.decoded.remove_oldest() {
                self.prepared.remove_oldest();
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct DecodedKey {
    pub(crate) image: u128,
    pub(crate) force_interpolation: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct PreparedKey {
    pub(crate) decoded: DecodedKey,
    pub(crate) target_size: (u32, u32),
    pub(crate) stencil_color: Option<[u8; 3]>,
    pub(crate) in_type3_glyph: bool,
}

pub(crate) struct DecodedImage {
    // Premultiplied with `alpha`, but not with `mask`, which is drawn separately.
    pub(crate) color: ImageData,
    pub(crate) alpha: Option<LumaData>,
    pub(crate) mask: Option<LumaData>,
    pub(crate) target_size: (u32, u32),
}

impl DecodedImage {
    // Decoders only reduce images by powers of two, so similar target sizes give the same image.
    fn is_reusable(&self, target_size: (u32, u32)) -> bool {
        self.sizes()
            .all(|s| s.reduction(self.target_size) == s.reduction(target_size))
    }

    // Images whose dictionary has the wrong size are reduced differently.
    fn has_expected_size(&self) -> bool {
        self.sizes().all(|s| {
            let factor = 1 << s.reduction(self.target_size);
            let (width, height) = s.original;

            s.decoded == s.original
                || s.decoded == (width.div_ceil(factor), height.div_ceil(factor))
        })
    }

    fn sizes(&self) -> impl Iterator<Item = DecodedSize> {
        let color = DecodedSize::new(
            (self.color.width(), self.color.height()),
            self.color.scale_factors(),
        );
        let masks = self.alpha.iter().chain(&self.mask);

        std::iter::once(color)
            .chain(masks.map(|m| DecodedSize::new((m.width, m.height), m.scale_factors)))
    }

    fn size(&self) -> usize {
        let color = match &self.color {
            ImageData::Rgb(rgb) => rgb.data.len(),
            ImageData::Luma(luma) => luma.data.len(),
        };
        let masks = self.alpha.iter().chain(&self.mask);

        color + masks.map(|m| m.data.len()).sum::<usize>()
    }
}

struct DecodedSize {
    decoded: (u32, u32),
    original: (u32, u32),
}

impl DecodedSize {
    fn new((width, height): (u32, u32), (x_scale, y_scale): (f32, f32)) -> Self {
        Self {
            decoded: (width, height),
            original: (
                (width as f32 * x_scale).round() as u32,
                (height as f32 * y_scale).round() as u32,
            ),
        }
    }

    fn reduction(&self, target_size: (u32, u32)) -> u32 {
        let reduction = |len: u32, target: u32| len.checked_div(target)?.checked_ilog2();

        reduction(self.original.0, target_size.0)
            .min(reduction(self.original.1, target_size.1))
            .unwrap_or(0)
    }
}

pub(crate) struct PreparedImage {
    pub(crate) color: ImageLayer,
    pub(crate) mask: Option<ImageLayer>,
}

impl PreparedImage {
    pub(crate) fn layers(&self) -> impl Iterator<Item = &ImageLayer> {
        std::iter::once(&self.color).chain(&self.mask)
    }

    fn size(&self) -> usize {
        self.layers()
            .map(|l| l.pixmap.data_as_u8_slice().len())
            .sum()
    }
}

pub(crate) struct ImageLayer {
    pub(crate) pixmap: Arc<Pixmap>,
    pub(crate) quality: ImageQuality,
    pub(crate) decoded_size: (u32, u32),
    pub(crate) resized_size: Option<(u32, u32)>,
    pub(crate) scale: Affine,
}

struct Lru<K, V> {
    entries: FxHashMap<K, Vec<Entry<V>>>,
    by_last_use: BTreeMap<u64, K>,
    uses: u64,
    size: usize,
}

impl<K: Copy + Eq + Hash, V> Lru<K, V> {
    fn get(&mut self, key: &K, is_match: impl Fn(&V) -> bool) -> Option<Rc<V>> {
        let entries = self.entries.get_mut(key)?;
        let entry = entries.iter_mut().find(|e| is_match(&e.value))?;
        self.by_last_use.remove(&entry.last_use);
        self.uses += 1;
        self.by_last_use.insert(self.uses, *key);
        entry.last_use = self.uses;

        Some(entry.value.clone())
    }

    fn insert(&mut self, key: K, value: Rc<V>, size: usize) {
        self.uses += 1;
        self.size += size;
        self.by_last_use.insert(self.uses, key);
        self.entries.entry(key).or_default().push(Entry {
            value,
            size,
            last_use: self.uses,
        });
    }

    fn remove_oldest(&mut self) -> bool {
        let Some((last_use, key)) = self.by_last_use.pop_first() else {
            return false;
        };

        if let hash_map::Entry::Occupied(mut entries) = self.entries.entry(key) {
            entries.get_mut().retain(|e| {
                let keep = e.last_use != last_use;
                if !keep {
                    self.size -= e.size;
                }

                keep
            });

            if entries.get().is_empty() {
                entries.remove();
            }
        }

        true
    }
}

impl<K, V> Default for Lru<K, V> {
    fn default() -> Self {
        Self {
            entries: FxHashMap::default(),
            by_last_use: BTreeMap::new(),
            uses: 0,
            size: 0,
        }
    }
}

struct Entry<V> {
    value: Rc<V>,
    size: usize,
    last_use: u64,
}

#[cfg(test)]
mod tests {
    use super::{DecodedImage, DecodedKey, ImageCache, ImageLayer, PreparedImage, PreparedKey};
    use hayro_interpret::{ImageData, LumaData};
    use kurbo::Affine;
    use std::rc::Rc;
    use std::sync::Arc;
    use vello_cpu::Pixmap;
    use vello_cpu::peniko::ImageQuality;

    fn decoded_key(image: u128) -> DecodedKey {
        DecodedKey {
            image,
            force_interpolation: false,
        }
    }

    fn prepared_key(image: u128) -> PreparedKey {
        PreparedKey {
            decoded: decoded_key(image),
            target_size: (0, 0),
            stencil_color: None,
            in_type3_glyph: false,
        }
    }

    fn luma((width, height): (u32, u32), original: (u32, u32)) -> LumaData {
        LumaData {
            data: vec![0; (width * height) as usize],
            width,
            height,
            interpolate: false,
            scale_factors: (
                original.0 as f32 / width as f32,
                original.1 as f32 / height as f32,
            ),
        }
    }

    fn decoded(color: LumaData, mask: Option<LumaData>, target_size: (u32, u32)) -> DecodedImage {
        DecodedImage {
            color: ImageData::Luma(color),
            alpha: None,
            mask,
            target_size,
        }
    }

    fn insert_decoded(cache: &mut ImageCache, image: u128, size: u32) {
        let image_data = decoded(luma((size, 1), (size, 1)), None, (size, 1));
        cache.insert_decoded(decoded_key(image), Rc::new(image_data));
    }

    fn insert_prepared(cache: &mut ImageCache, image: u128, size: usize) {
        let color = ImageLayer {
            pixmap: Arc::new(Pixmap::new(size as u16 / 4, 1)),
            quality: ImageQuality::Low,
            decoded_size: (0, 0),
            resized_size: None,
            scale: Affine::IDENTITY,
        };
        cache.insert_prepared(
            prepared_key(image),
            Rc::new(PreparedImage { color, mask: None }),
        );
    }

    fn cached(cache: &ImageCache) -> (Vec<u128>, Vec<u128>) {
        assert!(cache.decoded.size + cache.prepared.size <= cache.max_size);

        (
            cache
                .decoded
                .by_last_use
                .values()
                .map(|k| k.image)
                .collect(),
            cache
                .prepared
                .by_last_use
                .values()
                .map(|k| k.decoded.image)
                .collect(),
        )
    }

    #[test]
    fn decoded_images_are_evicted_first() {
        let mut cache = ImageCache::new(100);
        insert_prepared(&mut cache, 1, 40);
        insert_decoded(&mut cache, 2, 20);
        insert_decoded(&mut cache, 3, 20);
        assert_eq!(cached(&cache), (vec![2, 3], vec![1]));

        cache.get_decoded(&decoded_key(2), (20, 1));
        insert_prepared(&mut cache, 4, 40);
        assert_eq!(cached(&cache), (vec![2], vec![1, 4]));

        cache.get_prepared(&prepared_key(1), |_| true);
        insert_prepared(&mut cache, 5, 40);
        assert_eq!(cached(&cache), (vec![], vec![1, 5]));
    }

    #[test]
    fn images_over_the_limit_are_not_cached() {
        let mut cache = ImageCache::new(100);
        insert_prepared(&mut cache, 1, 60);
        insert_decoded(&mut cache, 2, 20);
        insert_decoded(&mut cache, 3, 60);
        insert_prepared(&mut cache, 4, 120);

        assert_eq!(cached(&cache), (vec![2], vec![1]));
    }

    #[test]
    fn decoded_images_are_reused_for_similar_sizes() {
        let image = decoded(luma((13, 18), (13, 18)), None, (13, 18));
        assert!(image.is_reusable((12, 17)));
        assert!(!image.is_reusable((6, 9)));

        // At the second size, only the mask is reduced.
        let mask = luma((26, 35), (26, 35));
        let image = decoded(luma((13, 18), (13, 18)), Some(mask), (13, 18));
        assert!(!image.is_reusable((12, 17)));
    }

    #[test]
    fn images_with_an_unexpected_size_are_not_cached() {
        let mut cache = ImageCache::new(2000);
        for (image, size) in (1..).zip([(30, 40), (8, 10), (5, 7)]) {
            let image_data = decoded(luma(size, (30, 40)), None, (4, 6));
            cache.insert_decoded(decoded_key(image), Rc::new(image_data));
        }

        assert!(cache.get_decoded(&decoded_key(1), (4, 6)).is_some());
        assert!(cache.get_decoded(&decoded_key(2), (4, 6)).is_some());
        assert!(cache.get_decoded(&decoded_key(3), (4, 6)).is_none());
    }
}
