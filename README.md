MARIO FUN GAME

**This is an interactive, webcam-controlled recreation of the classic Chrome T-Rex runner. Instead of hitting the spacebar, you use **hand gestures** detected by your webcam to control the dinosaur!

Built with **Python**, **OpenCV**, **MediaPipe**, and **Pygame**.
## 🎮 How to Play

The game is controlled entirely by your hand movements:

| Action | Gesture | Description |
| :--- | :--- | :--- |
| **Jump** | ☝️ **1 Finger** | Raise your **Index** finger. |
| **Duck** | ✌️ **2 Fingers** | Raise your **Index + Middle** fingers. |
| **Run** | ✊ **Fist / No Hand** | Keep your hand closed or out of frame. |
| **Restart** | 🖐️ **Open Palm** | Show **4+ fingers** on the "Game Over" screen. |

---

## 🚀 Getting Started

### Prerequisites

*   **Python 3.10** or higher.
*   A working **Webcam**.

### Installation




2.  **Install dependencies**:
    It is recommended to use a virtual environment, but you can install directly:
    ```bash
    pip install opencv-python mediapipe pygame
    ```

### Running the Game

1.  **Start the application**:
    ```bash
    python main.py
    ```

2.  **Allow Camera Access**:
    *   The first time you run it, the game will download the required MediaPipe hand-tracking model (~6 MB).
    *   Ensure your terminal or OS allows the application to access the webcam.
---

## 🛠️ Troubleshooting

*   **"Unable to access webcam"**: Make sure no other app (Zoom, Teams, etc.) is using your camera.
*   **Laggy tracking**: Ensure you are in a well-lit room. The hand tracking works best with good contrast.
*   ** gestures not working**: Show your hand clearly to the camera. The preview window in the top-right shows what the computer sees.

## 📜 License

This project is open-source. Feel free to remix and modify!

made by Maneet Pocket Joystick
