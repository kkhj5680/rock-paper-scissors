play the rock-paper-scissors game
import cv2
import mediapipe as mp
import numpy as np
import random
import time

# MediaPipe 손 인식 초기화
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,                # 한 개의 손만 인식
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5)
mp_drawing = mp.solutions.drawing_utils

# 게임 관련 변수
options = ['rock', 'paper', 'scissors']
computer_choice = ''
player_choice = ''
winner = ''
score = {'player': 0, 'computer': 0}

# 게임 상태 관리
game_state = 'ready' # 'ready', 'playing', 'show_result'
last_gesture_time = 0

# 제스처 판단 함수
def recognize_gesture(hand_landmarks):
    landmarks = hand_landmarks.landmark

    # 손가락 끝 랜드마크 인덱스
    # 엄지, 검지, 중지, 약지, 소지 순서
    tip_ids = [4, 8, 12, 16, 20]

    # 손가락이 펴졌는지 확인하는 리스트
    fingers_open = []

    # 엄지 판별 (x좌표 기준)
    # 엄지 끝이 엄지 중간 마디보다 왼쪽에 있으면 편 것으로 간주 (오른손 기준)
    if landmarks[tip_ids[0]].x < landmarks[tip_ids[0] - 1].x:
        fingers_open.append(1)
    else:
        fingers_open.append(0)

    # 나머지 네 손가락 판별 (y좌표 기준)
    for i in range(1, 5):
        # 손가락 끝 마디가 중간 마디보다 위에 있으면 편 것으로 간주
        if landmarks[tip_ids[i]].y < landmarks[tip_ids[i] - 2].y:
            fingers_open.append(1)
        else:
            fingers_open.append(0)

    total_fingers = sum(fingers_open)

    # 제스처 판단 로직
    if total_fingers == 0:
        return 'rock'
    elif total_fingers == 5:
        return 'paper'
    elif total_fingers == 2 and fingers_open[1] and fingers_open[2]: # 검지와 중지만 편 경우
        return 'scissors'
    
    return '' # 인식되지 않은 제스처

# 웹캠 열기
cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # 좌우반전 및 BGR -> RGB 변환
    frame = cv2.flip(frame, 1)
    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # MediaPipe로 손 인식 수행
    results = hands.process(image)
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    if game_state == 'ready':
        # 준비 상태 텍스트 표시
        cv2.putText(image, "Show your hand to start countdown", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
        if results.multi_hand_landmarks:
            game_state = 'playing'
            last_gesture_time = time.time() # 카운트다운 시작 시간 기록
    
    elif game_state == 'playing':
        countdown = 3 - int(time.time() - last_gesture_time)
        if countdown > 0:
            cv2.putText(image, str(countdown), (300, 250), cv2.FONT_HERSHEY_SIMPLEX, 5, (0, 0, 255), 10)
        else:
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    player_choice = recognize_gesture(hand_landmarks)
                    if player_choice: # 제스처가 인식되면 결과 상태로 변경
                        computer_choice = random.choice(options)
                        game_state = 'show_result'
                        last_gesture_time = time.time() # 결과 보여주는 시간 기록
                        
                        # 승패 결정
                        if player_choice == computer_choice:
                            winner = 'Draw'
                        elif (player_choice == 'rock' and computer_choice == 'scissors') or \
                             (player_choice == 'paper' and computer_choice == 'rock') or \
                             (player_choice == 'scissors' and computer_choice == 'paper'):
                            winner = 'Player Wins!'
                            score['player'] += 1
                        else:
                            winner = 'Computer Wins!'
                            score['computer'] += 1

    elif game_state == 'show_result':
        # 결과 텍스트 표시
        cv2.putText(image, f"Player: {player_choice.upper()}", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(image, f"Computer: {computer_choice.upper()}", (50, 150), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        cv2.putText(image, winner, (150, 250), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 0), 3)

        # 3초 후 준비 상태로 복귀
        if time.time() - last_gesture_time > 3:
            game_state = 'ready'

    # 손 랜드마크 그리기
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(image, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            
    # 점수판 표시
    cv2.putText(image, f"Score - Player: {score['player']} | Computer: {score['computer']}", (50, 450), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)

    # 화면에 출력
    cv2.imshow('Rock Paper Scissors Game', image)

    # 'q' 키를 누르면 종료
    if cv2.waitKey(5) & 0xFF == ord('q'):
        break

# 자원 해제
cap.release()
cv2.destroyAllWindows()
