# Test notes

The files in `baselines/` record CPU output from ODII 0.1 with torch 2.2.2 and OpenCV 4.9. The parity tests skip themselves if your OpenCV minor version is different, because `cv2.resize` output changes between versions.
