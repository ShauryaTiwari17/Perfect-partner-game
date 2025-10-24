import tkinter as tk
from tkinter import messagebox
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

# Elo system functions
def probability(rating_a, rating_b):
    return 1 / (1 + 10 ** ((rating_b - rating_a) / 400))

def update(rating_a, rating_b, winner, k=32):
    Ea = probability(rating_a, rating_b)
    Sa = 1 if winner == 'A' else 0
    Ra = rating_a + k * (Sa - Ea)
    Rb = rating_b + k * ((1 - Sa) - (1 - Ea))
    return round(Ra), round(Rb)

# ML model training (runs once)
def train_model():
    data = []
    for i in range(100):
        r1 = np.random.randint(1000, 2500)
        r2 = np.random.randint(1000, 2500)
        winner = 1 if r1 > r2 else 0
        data.append([r1, r2, winner])

    df = pd.DataFrame(data, columns=["rating_1", "rating_2", "chosen"])
    X = df[["rating_1", "rating_2"]]
    y = df["chosen"]

    model = LogisticRegression()
    model.fit(X, y)
    return model

model = train_model()

def simulate():
    try:
        EA = int(entry_EA.get())
        EB = int(entry_EB.get())
        EC = int(entry_EC.get())
        ED = int(entry_ED.get())

        ratings = {'EA': EA, 'EB': EB, 'EC': EC, 'ED': ED}

        
        if EA > EB and EA > EC and EA > ED:
            top_player = 'EA'
            top_rating = EA
        elif EB > EA and EB > EC and EB > ED:
            top_player = 'EB'
            top_rating = EB
        elif EC > EA and EC > EB and EC > ED:
            top_player = 'EC'
            top_rating = EC
        elif ED > EA and ED > EB and ED > EC:
            top_player = 'ED'
            top_rating = ED
        else:
            messagebox.showwarning("Tie", "It’s a tie! Enter clearer ratings.")
            return

        sorted_players = sorted(ratings.items(), key=lambda x: x[1], reverse=True)
        second_player, second_rating = sorted_players[1]

        prob_win = model.predict_proba([[top_rating, second_rating]])[0][1]

        if prob_win > 0.5:
            winner = top_player
        else:
            winner = second_player

        result_text.set(
            f"💞 Top Two: {top_player} vs {second_player}\n\n"
            f"Probability {top_player} wins: {prob_win:.2f}\n"
            f"Probability {second_player} wins: {1 - prob_win:.2f}\n\n"
            f"💘 Winner: {winner}"
        )

    except ValueError:
        messagebox.showerror("Invalid Input", "Please enter valid integer ratings.")

# GUI setup
root = tk.Tk()
root.title("AI Match Predictor 💖 (Elo x Logistic Regression)")
root.geometry("420x500")
root.config(bg="#F8F4FF")

title = tk.Label(root, text="💞 AI Match Predictor 💞", font=("Arial Rounded MT Bold", 16), bg="#F8F4FF", fg="#7D3C98")
title.pack(pady=15)

desc = tk.Label(root, text="Enter ratings for EA, EB, EC, and ED:", bg="#F8F4FF", font=("Calibri", 12))
desc.pack()

# Entries
entry_frame = tk.Frame(root, bg="#F8F4FF")
entry_frame.pack(pady=10)

tk.Label(entry_frame, text="EA:", bg="#F8F4FF", font=("Calibri", 12)).grid(row=0, column=0, padx=5, pady=5)
entry_EA = tk.Entry(entry_frame, width=10)
entry_EA.grid(row=0, column=1)

tk.Label(entry_frame, text="EB:", bg="#F8F4FF", font=("Calibri", 12)).grid(row=1, column=0, padx=5, pady=5)
entry_EB = tk.Entry(entry_frame, width=10)
entry_EB.grid(row=1, column=1)

tk.Label(entry_frame, text="EC:", bg="#F8F4FF", font=("Calibri", 12)).grid(row=2, column=0, padx=5, pady=5)
entry_EC = tk.Entry(entry_frame, width=10)
entry_EC.grid(row=2, column=1)

tk.Label(entry_frame, text="ED:", bg="#F8F4FF", font=("Calibri", 12)).grid(row=3, column=0, padx=5, pady=5)
entry_ED = tk.Entry(entry_frame, width=10)
entry_ED.grid(row=3, column=1)

# Button
simulate_btn = tk.Button(root, text="💘 Simulate Match 💘", command=simulate, bg="#DDA0DD", fg="white",
                         font=("Arial Rounded MT Bold", 12), relief="flat", padx=15, pady=8)
simulate_btn.pack(pady=20)

# Output box
result_text = tk.StringVar()
result_label = tk.Label(root, textvariable=result_text, bg="#F8F4FF", fg="#4A235A", font=("Calibri", 12), justify="left")
result_label.pack(pady=10)

root.mainloop()
