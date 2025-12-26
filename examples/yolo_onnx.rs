use opencv::{
    prelude::*,
    videoio,
    highgui,
    imgproc,
    core::{Point, Scalar, Rect, Size, Vector, CV_32F},
};
use ort::session::Session;
use ndarray::{Array, ArrayD, IxDyn, s, CowArray, ArrayViewD};
use std::time::Instant;
use std::fs;
use opencv::core::AlgorithmHint;
use opencv::imgproc::FONT_HERSHEY_SIMPLEX;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::Tensor;

fn load_class_names(path: &str) -> anyhow::Result<Vec<String>> {
    let content = fs::read_to_string(path)?;
    Ok(content.lines().map(|s| s.to_string()).collect())
}


fn main() -> anyhow::Result<()> {
    // Initialize ONNX Runtime
    let mut session = Session::builder()?
        .with_optimization_level(GraphOptimizationLevel::Level3)?
        .commit_from_file("./examples/models/yolo11n.onnx")?;

    // Load class names
    let classes = load_class_names("./examples/models/coco.names")?;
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

    // YOLO input size
    let input_size = 640;

    loop {
        cam.read(&mut frame)?;
        if frame.empty() { break; }

        let (orig_h, orig_w) = (frame.rows(), frame.cols());

        // Resize and prepare input
        let mut resized = Mat::default();
        imgproc::resize(
            &frame,
            &mut resized,
            Size::new(input_size, input_size),
            0.0,
            0.0,
            imgproc::INTER_LINEAR
        )?;

        // Convert to RGB and normalize
        let mut rgb = Mat::default();
        imgproc::cvt_color(&resized, &mut rgb, imgproc::COLOR_BGR2RGB, 0, AlgorithmHint::ALGO_HINT_DEFAULT)?;

        // Convert to ndarray (NCHW format: batch, channels, height, width)
        let mut input_array = Array::zeros((1, 3, input_size as usize, input_size as usize));
        for c in 0..3 {
            for y in 0..input_size {
                for x in 0..input_size {
                    let pixel = rgb.at_2d::<opencv::core::Vec3b>(y, x)?;
                    input_array[[0, c as usize, y as usize, x as usize]] = pixel[c as usize] as f32 / 255.0;
                }
            }
        }
        // Run inference
        let input_tensor = Tensor::from_array(input_array);
        let outputs = session.run(ort::inputs![input_tensor.unwrap().view()])?;
        let output = outputs[0].try_extract_tensor::<f32>()?;
        let (shape, data) = outputs[0].try_extract_tensor::<f32>()?;

        // Convert to ndarray view
        let shape_usize: Vec<usize> = shape.iter().map(|&x| x as usize).collect();
        let output_view = ArrayViewD::from_shape(IxDyn(&shape_usize), data)?;

        // Process detections
        let conf_threshold = 0.5;
        let nms_threshold = 0.4;

        let mut boxes = Vector::<Rect>::new();
        let mut confidences = Vector::<f32>::new();
        let mut class_ids = Vector::<i32>::new();

        // YOLOv8/v11 output shape is typically [1, 84, 8400] or [1, num_classes+4, num_boxes]
        // where first 4 values are [x, y, w, h] and rest are class scores
        let output_shape = output_view.shape();
        println!("Output shape: {:?}", output_shape);

        // Transpose if needed - output is usually [1, 84, 8400]
        let num_detections = output_shape[2];
        let num_fields = output_shape[1];

        for i in 0..num_detections {
            // Get detection data
            let mut max_score = 0.0_f32;
            let mut max_class_id = 0;

            // Find max class score (indices 4 onwards are class scores)
            for j in 4..num_fields {
                let score = output_view[[0, j, i]];
                if score > max_score {
                    max_score = score;
                    max_class_id = j - 4;
                }
            }

            if max_score > conf_threshold {
                // Get bounding box (YOLO format: center_x, center_y, width, height)
                let x = output_view[[0, 0, i]];
                let y = output_view[[0, 1, i]];
                let w = output_view[[0, 2, i]];
                let h = output_view[[0, 3, i]];

                // Scale to original image size
                let x_scale = orig_w as f32 / input_size as f32;
                let y_scale = orig_h as f32 / input_size as f32;

                let center_x = (x * x_scale) as i32;
                let center_y = (y * y_scale) as i32;
                let width = (w * x_scale) as i32;
                let height = (h * y_scale) as i32;

                let left = center_x - width / 2;
                let top = center_y - height / 2;

                boxes.push(Rect::new(left, top, width, height));
                confidences.push(max_score);
                class_ids.push(max_class_id as i32);
            }
        }

        // Apply Non-Maximum Suppression
        let mut indices = Vector::<i32>::new();
        opencv::dnn::nms_boxes(
            &boxes,
            &confidences,
            conf_threshold,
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

            let class_name = classes.get(class_id as usize)
                .map(|s| s.as_str())
                .unwrap_or("unknown");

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