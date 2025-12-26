use opencv::{
    prelude::*,
    videoio,
    highgui,
    imgproc,
    dnn,
    core::{Point, Scalar, Rect, Size, Vector},
};
use std::time::Instant;
use std::fs;
use opencv::imgproc::FONT_HERSHEY_SIMPLEX;

fn load_class_names(path: &str) -> anyhow::Result<Vec<String>> {
    let content = fs::read_to_string(path)?;
    Ok(content.lines().map(|s| s.to_string()).collect())
}

fn main() -> anyhow::Result<()> {
    // Load YOLO model
    let mut net = dnn::read_net_from_onnx("examples/models/yolo11n.onnx")?;
    // Or for Darknet format:
    // let mut net = dnn::read_net_from_darknet("yolov3-tiny.cfg", "yolov3-tiny.weights")?;

    // Load class names
    let classes = load_class_names("coco.names")?;
    println!("Loaded {} classes", classes.len());

    let mut cam = videoio::VideoCapture::new(4, videoio::CAP_V4L2)?;
    cam.set(videoio::CAP_PROP_FOURCC,
            videoio::VideoWriter::fourcc('M', 'J', 'P', 'G')? as f64)?;
    cam.set(videoio::CAP_PROP_FRAME_WIDTH, 640.0)?;
    cam.set(videoio::CAP_PROP_FRAME_HEIGHT, 480.0)?;

    let window = "YOLO Detection";
    highgui::named_window(window, highgui::WINDOW_AUTOSIZE)?;

    let mut frame = Mat::default();
    let mut last_time = Instant::now();

    loop {
        cam.read(&mut frame)?;
        if frame.empty() { break; }

        // Prepare input blob for YOLO
        let blob = dnn::blob_from_image(
            &frame,
            1.0 / 255.0,           // Scale factor
            Size::new(416, 416),   // Input size for YOLO
            Scalar::default(),     // Mean subtraction
            true,                  // Swap RB channels
            false,                 // Crop
            opencv::core::CV_32F
        )?;

        // Run inference
        net.set_input(&blob, "", 1.0, Scalar::default())?;
        let mut detections = Vector::<Mat>::new();
        net.forward(
            &mut detections,
            &net.get_unconnected_out_layers_names()?
        )?;

        // Process detections
        let conf_threshold = 0.5;
        let nms_threshold = 0.4;

        let mut boxes = Vector::<Rect>::new();
        let mut confidences = Vector::<f32>::new();
        let mut class_ids = Vector::<i32>::new();

        for detection in detections.iter() {
            for i in 0..detection.rows() {
                let row = detection.row(i)?;
                let scores = row.col_range(&opencv::core::Range::new(5, row.cols())?)?;

                let mut max_score = 0.0;
                let mut max_idx = opencv::core::Point::default();
                opencv::core::min_max_loc(
                    &scores,
                    None,
                    Some(&mut max_score),
                    None,
                    Some(&mut max_idx),
                    &opencv::core::no_array()
                )?;

                if max_score > conf_threshold {
                    let data = row.data_typed::<f32>()?;
                    let center_x = (data[0] * frame.cols() as f32) as i32;
                    let center_y = (data[1] * frame.rows() as f32) as i32;
                    let width = (data[2] * frame.cols() as f32) as i32;
                    let height = (data[3] * frame.rows() as f32) as i32;

                    let left = center_x - width / 2;
                    let top = center_y - height / 2;

                    boxes.push(Rect::new(left, top, width, height));
                    confidences.push(max_score as f32);
                    class_ids.push(max_idx.x);
                }
            }
        }

        // Apply Non-Maximum Suppression
        let mut indices = Vector::<i32>::new();
        dnn::nms_boxes(
            &boxes,
            &confidences,
            conf_threshold as f32,
            nms_threshold,
            &mut indices,
            1.0,
            0
        )?;

        // Draw detections
        for idx in indices.iter() {
            let box_ = boxes.get(idx as usize)?;
            let class_id = class_ids.get(idx as usize)?;
            let confidence = confidences.get(idx as usize)?;

            let class_name = &classes[class_id as usize];

            // Draw bounding box
            imgproc::rectangle(
                &mut frame,
                box_,
                Scalar::new(0., 255., 0., 0.),
                2,
                imgproc::LINE_8,
                0
            )?;

            // Draw label
            let label = format!("{}: {:.2}", class_name, confidence);
            imgproc::put_text(
                &mut frame,
                &label,
                Point::new(box_.x, box_.y - 5),
                FONT_HERSHEY_SIMPLEX,
                0.5,
                Scalar::new(0., 255., 0., 0.),
                1,
                imgproc::LINE_8,
                false
            )?;
        }

        // Show FPS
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

        highgui::imshow(window, &frame)?;
        if highgui::wait_key(1)? == 113 { break; }
    }

    Ok(())
}