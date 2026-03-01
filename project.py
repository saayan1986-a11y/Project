import cv2
import mediapipe as mp
import pyautogui

SMOOTHING = 0.3        
WIN_NAME = "Hand Control - LARGE WINDOW"
WIN_WIDTH, WIN_HEIGHT = 1280, 720  

pyautogui.FAILSAFE = False
pyautogui.PAUSE = 0
cam = cv2.VideoCapture(0)

cv2.namedWindow(WIN_NAME, cv2.WINDOW_NORMAL)
cv2.resizeWindow(WIN_NAME, WIN_WIDTH, WIN_HEIGHT)
cv2.setWindowProperty(WIN_NAME, cv2.WND_PROP_TOPMOST, 1)

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

screen_w, screen_h = pyautogui.size()
prev_x, prev_y = 0, 0

while True:
    success, frame = cam.read()
    if not success: break

    frame = cv2.flip(frame, 1)
    frame_large = cv2.resize(frame, (WIN_WIDTH, WIN_HEIGHT))
    
    h, w, _ = frame.shape
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame_large, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            
            landmarks = hand_landmarks.landmark
            index = landmarks[8]
            thumb = landmarks[4]

            target_x = (index.x - 0.2) * 1.5 * screen_w
            target_y = (index.y - 0.2) * 1.5 * screen_h

            curr_x = prev_x + (target_x - prev_x) * SMOOTHING
            curr_y = prev_y + (target_y - prev_y) * SMOOTHING
            
            pyautogui.moveTo(curr_x, curr_y, _pause=False)
            prev_x, prev_y = curr_x, curr_y

            dist = ((thumb.x - index.x)**2 + (thumb.y - index.y)**2)**0.5
            if dist < 0.04:
                cv2.putText(frame_large, "CLICK!", (100, 100), 
                            cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 5)
                pyautogui.click()
                pyautogui.sleep(0.3)

    cv2.imshow(WIN_NAME, frame_large)

    if cv2.waitKey(1) & 0xFF == ord('q') or cv2.getWindowProperty(WIN_NAME, cv2.WND_PROP_VISIBLE) < 1:
        break

cam.release()
cv2.destroyAllWindows()
