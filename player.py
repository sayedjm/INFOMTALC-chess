import re

import chess
import torch

from peft import PeftModel
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from chess_tournament import Player


class TransformerPlayer(Player):
    def __init__(self, name: str = "student_sayedjm"):
        super().__init__(name)
        torch.cuda.empty_cache()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        base_model_id = "ministral/Ministral-3b-instruct"
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

        self.tokenizer = AutoTokenizer.from_pretrained(base_model_id)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_id,
            quantization_config=bnb_config,
            device_map="auto"
        )

        lora_model_id = "sayedjm/Ministral-3b-instruct_fine_tunning_v3"
        self.model = PeftModel.from_pretrained(base_model, lora_model_id)
        self.model.eval()

        self.uci_pattern = re.compile(r"([a-h][1-8][a-h][1-8][qrbn]?)")

    def get_move(self, fen: str) -> str | None:
        board = chess.Board(fen)
        prompt = f"FEN: {fen}\nMove:\n"
        legal_moves = [m.uci() for m in board.legal_moves]

        if not legal_moves:
            return None

        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)

        try:
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=5,
                    do_sample=False,
                    temperature=0.1,
                    eos_token_id=self.tokenizer.eos_token_id,
                    pad_token_id=self.tokenizer.pad_token_id
                )

            decoded = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            match = self.uci_pattern.search(decoded.split("Move:\n")[-1])

            if match:
                move_str = match.group(1).lower()
                if move_str in legal_moves:
                    # print(f"Predict move (direct): {move_str}")
                    return move_str

            move_scores = []
            prompt_ids = self.tokenizer.encode(prompt, return_tensors="pt").to(self.device)

            with torch.no_grad():
                for move_uci in legal_moves:
                    full_ids = self.tokenizer.encode(prompt + move_uci, return_tensors="pt").to(self.device)
                    outputs = self.model(full_ids)
                    logits = outputs.logits

                    move_token_ids = full_ids[0, prompt_ids.shape[1]:]
                    relevant_logits = logits[0, prompt_ids.shape[1] - 1: -1, :]

                    log_probs = F.log_softmax(relevant_logits, dim=-1)

                    total_move_score = 0
                    for i, tid in enumerate(move_token_ids):
                        total_move_score += log_probs[i, tid].item()

                    move_scores.append((total_move_score, move_uci))

            best_move = max(move_scores, key=lambda x: x[0])[1]
            return best_move

        except Exception as e:
            #print(f"Error: {e}")
            return None
