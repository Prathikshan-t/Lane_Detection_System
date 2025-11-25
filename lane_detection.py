import cv2
import numpy as np

previous_left_fit_average = None
previous_right_fit_average = None


def canny(img):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)
    return edges


def region_of_interest(img):
    height = img.shape[0]
    width = img.shape[1]

    # Improved trapezoid ROI for better accuracy
    polygons = np.array([[
        (int(width * 0.1), height),
        (int(width * 0.45), int(height * 0.6)),
        (int(width * 0.55), int(height * 0.6)),
        (int(width * 0.9), height)
    ]])

    mask = np.zeros_like(img)
    cv2.fillPoly(mask, polygons, 255)

    masked_image = cv2.bitwise_and(img, mask)
    return masked_image


def make_coordinates(img, line_parameters):
    slope, intercept = line_parameters
    y1 = img.shape[0]
    y2 = int(y1 * 0.6)  # upper point of the lane line

    x1 = int((y1 - intercept) / slope)
    x2 = int((y2 - intercept) / slope)

    return np.array([x1, y1, x2, y2])


def average_lines(img, lines):
    global previous_left_fit_average, previous_right_fit_average

    left_fit = []
    right_fit = []

    if lines is None:
        return None

    for line in lines:
        x1, y1, x2, y2 = line.reshape(4)
        parameters = np.polyfit((x1, x2), (y1, y2), 1)
        slope = parameters[0]
        intercept = parameters[1]

        if slope < 0:  # left lane
            left_fit.append((slope, intercept))
        else:  # right lane
            right_fit.append((slope, intercept))

    # Fallback if one side missing
    if len(left_fit) > 0:
        left_fit_average = np.average(left_fit, axis=0)
        previous_left_fit_average = left_fit_average
    else:
        left_fit_average = previous_left_fit_average

    if len(right_fit) > 0:
        right_fit_average = np.average(right_fit, axis=0)
        previous_right_fit_average = right_fit_average
    else:
        right_fit_average = previous_right_fit_average

    if left_fit_average is None or right_fit_average is None:
        return None

    left_line = make_coordinates(img, left_fit_average)
    right_line = make_coordinates(img, right_fit_average)

    return np.array([left_line, right_line])


def display_lines(img, lines):
    line_image = np.zeros_like(img)

    if lines is None:
        return line_image

    for line in lines:
        x1, y1, x2, y2 = line.reshape(4)
        cv2.line(line_image, (x1, y1), (x2, y2), (255, 0, 0), 10)

    return line_image


def main():
    cap = cv2.VideoCapture("D:/Lane_detection/videos/road.mp4")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Step 1: Canny
        canny_image = canny(frame)

        # Step 2: ROI
        cropped_canny = region_of_interest(canny_image)

        # Step 3: Hough Transform
        lines = cv2.HoughLinesP(
            cropped_canny,
            rho=2,
            theta=np.pi/180,
            threshold=100,
            minLineLength=40,
            maxLineGap=5
        )

        # Step 4: Average left + right
        averaged_lines = average_lines(frame, lines)

        # Step 5: Draw final lane overlay
        line_image = display_lines(frame, averaged_lines)

        # Step 6: Overlay on original frame
        combo_image = cv2.addWeighted(frame, 0.8, line_image, 1, 0)

        cv2.imshow("Lane Detection", combo_image)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
