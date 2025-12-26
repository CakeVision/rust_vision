use std::time::Instant;
use opencv::prelude::*;
use opencv::{core, highgui, imgcodecs, imgproc, videoio};
use opencv::core::{AlgorithmHint, Point, Scalar};
use opencv::imgproc::FONT_HERSHEY_SIMPLEX;
use opencv::videoio::VideoCapture;

fn main() -> anyhow::Result<()> {
    println!("Hello, world!");
    // let cams = list_cameras()?;
    // for cam_id in list_cameras()? {
    //     println!("Camera {}", cam_id);
    // }
    let mut cam = videoio::VideoCapture::new(4, videoio::CAP_V4L2)?;
    setup_camera(&mut cam)?;
    capture_frame(&mut cam)?;

    Ok(())
}

fn setup_camera(cam: &mut VideoCapture) -> anyhow::Result<()> {
    // Set MJPG format (index 2 from your v4l2-ctl output)
    cam.set(videoio::CAP_PROP_FOURCC,
            videoio::VideoWriter::fourcc('M', 'J', 'P', 'G')? as f64)?;

    // Set resolution and FPS
    cam.set(videoio::CAP_PROP_FRAME_WIDTH, 640.0)?;
    cam.set(videoio::CAP_PROP_FRAME_HEIGHT, 480.0)?;
    cam.set(videoio::CAP_PROP_FPS, 30.0)?;

    // Minimize buffering
    cam.set(videoio::CAP_PROP_BUFFERSIZE, 1.0)?;
    if !cam.is_opened()? {
        panic!("Unable to open camera!");
    }
    println!("Format: {}", cam.get(videoio::CAP_PROP_FOURCC)?);
    println!("FPS: {}", cam.get(videoio::CAP_PROP_FPS)?);
    println!("Resolution: {}x{}",
             cam.get(videoio::CAP_PROP_FRAME_WIDTH)?,
             cam.get(videoio::CAP_PROP_FRAME_HEIGHT)?);

    let has_manual_focus = cam.get(videoio::CAP_PROP_AUTOFOCUS)? == 0.0;
    println!("Manual focus available: {}", has_manual_focus);
    Ok(())
}

fn list_cameras() -> anyhow::Result<Vec<i32>> {
    let mut available = Vec::new();

    // Try indices 0-10 (usually enough)
    for i in 0..10 {
        let cam = videoio::VideoCapture::new(i, videoio::CAP_ANY)?;
        if cam.is_opened()? {
            available.push(i);
            drop(cam);
        }
    }

    Ok(available)
}

fn capture_frame(cam: &mut videoio::VideoCapture) -> anyhow::Result<()> {

    // cam.set(videoio::CAP_PROP_FPS, 30.0)?;
    let window = "Webcam";
    highgui::named_window(window, highgui::WINDOW_AUTOSIZE)?;

    let mut frame = Mat::default();
    let mut last_time = Instant::now();

    let mut frame = Mat::default();
    let mut last_time = Instant::now();
    let mut fps= 0.0;
    let mut focus = 0.0;

    loop {
        cam.read(&mut frame)?;
        if frame.empty() { break; }

        let elapsed = last_time.elapsed().as_secs_f32();
        let fps = 1.0 / elapsed;
        last_time = Instant::now();

        imgproc::put_text(
            &mut frame,
            &format!("FPS: {:.1}", fps),
            Point::new(10, 30),
            FONT_HERSHEY_SIMPLEX,
            1.0,
            Scalar::new(0., 255., 0., 0.),
            2,
            imgproc::LINE_8,
            false
        )?;
        imgproc::put_text(
            &mut frame,
            &format!("Focus: {:.1}", focus),
            Point::new(10, 60),
            FONT_HERSHEY_SIMPLEX,
            1.0,
            Scalar::new(0., 255., 0., 0.),
            2,
            imgproc::LINE_8,
            false
        )?;

        highgui::imshow(window, &frame)?;

        cam.set(videoio::CAP_PROP_FOCUS, focus)?;

        // Minimal wait - 1ms
        let key = highgui::wait_key(1)?;
        if key == 113 { break; }
        if key == 106 {
            if focus > 1.0 { focus -= 1.0; }

        }
        if key == 107  {
            if focus < 100.0 { focus += 1.0; }
        }
    }
    Ok(())

}
