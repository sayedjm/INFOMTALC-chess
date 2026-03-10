## Overview

This project was developed for the **INFOMTALC course** in the **Master’s programme in Applied Data Science at Utrecht University**.
The assignment was to build a **transformer-based chess-playing** for use in a tournament setting. The model takes a **FEN board state** as input and generates a **move in UCI format** as output.
For this project, I fine-tuned the **Ministral-3B-Instruct** model (`ministral/Ministral-3b-instruct`) to improve its ability to predict legal and relevant chess moves from board positions. The fine-tuning was done using **QLoRA**.
