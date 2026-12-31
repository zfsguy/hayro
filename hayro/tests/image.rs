use crate::render;
use hayro::hayro_interpret::InterpreterSettings;
use hayro::hayro_syntax::Pdf;
use hayro::hayro_syntax::page::Page;
use hayro::{PixmapSettings, RenderCache, RenderSettings};
use hayro_test_support::PdfBuilder;

fn image(content: &str, samples: &[u8]) -> Vec<u8> {
    PdfBuilder::with_content(content, "/XObject << /I 5 0 R >>")
        .stream(
            5,
            "/Subtype /Image /Width 1 /Height 2 /ColorSpace /DeviceRGB /BitsPerComponent 8",
            samples,
        )
        .build()
}

#[test]
fn enormous_scale() {
    render(image(
        "1000000 0 0 1 0 50 cm /I Do",
        &[255, 0, 0, 255, 0, 0],
    ));
}

#[test]
fn missing_rows() {
    render(image("100 0 0 100 0 0 cm /I Do", &[255, 0, 0]));
}

#[test]
fn downscaled_without_skipped_columns() {
    let ramp = (0..20).map(|x| x * 10).collect::<Vec<u8>>();
    let pdf = PdfBuilder::with_content("10.2 0 0 10 0 0 cm /I Do", "/XObject << /I 5 0 R >>")
        .stream(
            5,
            "/Subtype /Image /Width 20 /Height 1 /ColorSpace /DeviceGray /BitsPerComponent 8",
            ramp,
        )
        .build();
    let pixmap = render(pdf);
    let row = (1..9)
        .map(|x| pixmap.sample(x, pixmap.height() - 5).r)
        .collect::<Vec<_>>();

    assert_eq!(row, [25, 45, 65, 85, 105, 125, 145, 165]);
}

#[test]
fn same_image_at_different_positions() {
    let ramp = (0..20).map(|x| x * 10).collect::<Vec<u8>>();
    let draw = |content: &str| {
        let pdf = PdfBuilder::with_content(content, "/XObject << /I 5 0 R >>")
            .stream(
                5,
                "/Subtype /Image /Width 20 /Height 1 /ColorSpace /DeviceGray /BitsPerComponent 8",
                &ramp,
            )
            .build();
        let pixmap = render(pdf);

        (20..40).map(|x| pixmap.sample(x, 95).r).collect::<Vec<_>>()
    };

    // The first image covers 10 pixels, the second one 11.
    let second = "10.2 0 0 10 20.4 0 cm /I Do";
    let both = format!("q 10.2 0 0 10 0 0 cm /I Do Q {second}");

    assert_eq!(draw(&both), draw(second));
}

#[test]
fn same_image_with_different_colors() {
    let form = |color: &str| {
        format!(
            "/Subtype /Form /BBox [0 0 1 1] /Resources << /XObject << /I 5 0 R >> \
             /ColorSpace << /C [/Indexed /DeviceRGB 0 <{color}>] >> >>"
        )
    };
    let pdf = PdfBuilder::with_content(
        "q 20 0 0 20 0 0 cm /Red Do Q q 20 0 0 20 20 0 cm /Blue Do Q \
         /Invert gs 20 0 0 20 40 0 cm /Red Do",
        "/XObject << /Red 6 0 R /Blue 7 0 R >> /ExtGState << /Invert << /TR \
         << /FunctionType 2 /Domain [0 1] /C0 [1] /C1 [0] /N 1 >> >> >>",
    )
    .stream(
        5,
        "/Subtype /Image /Width 1 /Height 1 /ColorSpace /C /BitsPerComponent 8",
        [0],
    )
    .stream(6, &form("FF0000"), "/I Do")
    .stream(7, &form("0000FF"), "/I Do");

    let pixmap = render(pdf.build());
    let pixel = |x: usize| pixmap.data_as_u8_slice()[(90 * 100 + x) * 4..][..4].to_vec();

    assert_eq!(pixel(10), [255, 0, 0, 255]);
    assert_eq!(pixel(30), [0, 0, 255, 255]);
    assert_eq!(pixel(50), [0, 255, 255, 255]);
}

#[test]
fn same_image_with_different_settings() {
    fn render<'a>(page: &'a Page<'a>, cache: &RenderCache<'a>, interpolate: bool) -> Vec<u8> {
        let render_settings = RenderSettings {
            force_image_interpolation: interpolate,
            ..Default::default()
        };
        let pixmap = hayro::render(
            page,
            cache,
            &InterpreterSettings::default(),
            &render_settings,
            &PixmapSettings::default(),
        );

        pixmap.data_as_u8_slice().to_vec()
    }

    let samples = [255, 0, 0, 0, 0, 255];
    let pdf = Pdf::new(image("100 0 0 100 0 0 cm /I Do", &samples)).unwrap();
    let page = &pdf.pages()[0];
    let cache = RenderCache::new();

    for interpolate in [false, true, false] {
        let expected = render(page, &RenderCache::new(), interpolate);

        assert!(render(page, &cache, interpolate) == expected);
    }
}
