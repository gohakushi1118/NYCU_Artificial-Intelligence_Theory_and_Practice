import numpy as np
import matplotlib.pyplot as plt

def longcall(ST, K, c):
    return np.maximum(ST - K, 0) - c

def shortcall(ST, K, c):
    return c - np.maximum(ST - K, 0)

def longput(ST, K, p):
    return np.maximum(K - ST, 0) - p

def shortput(ST, K, p):
    return p - np.maximum(K - ST, 0)

S0 = 47734.63 # 當下的指數
strikes = np.arange(47000, 48501, 100)

# Call
call = {47000:1670, 47100:1630, 47200:1490, 47300:1440,
        47400:1390, 47500:1360, 47600:1240, 47700:1250,
        47800:1190, 47900:1120, 48000:1060, 48100:1000,
        48200: 985, 48300: 905, 48400: 855, 48500: 810}

# Put
# 48400 賣權當日無成交
put  = {47000: 755, 47100: 820, 47200: 850, 47300: 870,
        47400: 930, 47500: 930, 47600: 945, 47700:1020,
        47800:1070, 47900:1120, 48000:1150, 48100:1190,
        48200:1240, 48300:1350, 48400: None, 48500:1460}

# Range
ST = np.arange(45000, 51000)

"""## Q1
- 提供四種損益結構差異顯著的策略
- 兩種單邊策略 + 兩種價差策略
"""

# 單邊: 買進賣權 Long Put 47800
A = longput(ST, 47800, put[47800])

# 單邊: 賣出買權 Short Call 47700
B = shortcall(ST, 47700, call[47700])

# 價差: 熊市賣權價差 => 買 Put 48000 + 賣 Put 47200
C = longput(ST, 48000, put[48000]) + shortput(ST, 47200, put[47200])

# 價差: 熊市買權價差 => 賣 Call 47400 + 買 Call 48200
D = shortcall(ST, 47400, call[47400]) + longcall(ST, 48200, call[48200])

plt.figure(figsize=(10, 6))
plt.plot(ST, A, "r-", label="A: Long Put 47800")
plt.plot(ST, B, "b-", label="B: Short Call 47700")
plt.plot(ST, C, "g-", label="C: Bear Put Spread => Buy Put 48000 / Sell Put 47200")
plt.plot(ST, D, "m-", label="D: Bear Call Spread => Sell Call 47400 / Buy Call 48200")
plt.axvline(S0, color="gray", ls="--", lw=0.8)
plt.text(S0, plt.ylim()[1] * 0.9, " Spot=47734.63", color="gray")
plt.title("Q1")
plt.xlabel("Settlement Price")
plt.ylabel("Per Contract")
plt.legend()
plt.grid(alpha=0.3)
plt.show()

# Max profit / max loss
print("A: Long Put 47800, Max profit in range:", A.max(), ", Max loss in range:", A.min())
print("B: Short Call 47700, Max profit in range:", B.max(), ", Max loss in range:", B.min())
print("C: Bear Put Spread, Max profit in range:", C.max(), ", Max loss in range:", C.min())
print("D: Bear Call Spread, Max profit in range:", D.max(), ", Max loss in range:", D.min())

"""## Q2
- 指數落在 48,000 附近
- 組出兩組 Butterfly Spread 與兩組 Straddle。
"""

# 買權蝶式 Butterfly: 買 Call 47500 + 賣 2 × Call 48000 + 買 Call 48500
A = (longcall(ST, 47500, call[47500]) + 2 * shortcall(ST, 48000, call[48000]) + longcall(ST, 48500, call[48500]))

# 賣權蝶式 Butterfly: 買 Put 47700 + 賣 2 × Put 48000 + 買 Put 48300
B = (longput(ST, 47700, put[47700]) + 2 * shortput(ST, 48000, put[48000]) + longput(ST, 48300, put[48300]))

# 賣出跨式 Short Straddle: 賣 Call 48000 + 賣 Put 48000
C = shortcall(ST, 48000, call[48000]) + shortput(ST, 48000, put[48000])

# 賣出跨式 Short Straddle: 賣 Call 47900 + 賣 Put 47900
D = shortcall(ST, 47900, call[47900]) + shortput(ST, 47900, put[47900])

plt.figure(figsize=(10, 6))
plt.plot(ST, A, "r-", label="A: Long Call Butterfly 47500/48000/48500")
plt.plot(ST, B, "b-", label="B: Long Put Butterfly 47700/48000/48300")
plt.plot(ST, C, "g-", label="C: Short Straddle 48000")
plt.plot(ST, D, "m-", label="D: Short Straddle 47900")
plt.axvline(48000, color="gray", ls="--", lw=0.8)
plt.text(48000, plt.ylim()[1] * 0.95, "Expected settlement=48000", color="gray")
plt.title("Q2")
plt.xlabel("Settlement Price")
plt.ylabel("Per Contract")
plt.legend()
plt.show()

# Max profit / max loss
print("A: Long Call Butterfly 47500/48000/48500, Max profit in range:", A.max(), ", Max loss in range:", A.min())
print("B: Long Put Butterfly 47700/48000/48300, Max profit in range:", B.max(), ", Max loss in range:", B.min())
print("C: Short Straddle 48000, Max profit in range:", C.max(), ", Max loss in range:", C.min())
print("D: Short Straddle 47900, Max profit in range:", D.max(), ", Max loss in range:", D.min())

"""## Q3

- 試以此報價中的四口選擇權組出最大套利空間
"""

# 48400 的賣權當日無成交價
valid = [K for K in strikes if put[K] is not None]

V = {K: K + call[K] - put[K] for K in valid}


Kmax = max(valid, key=lambda k: V[k])
Kmin = min(valid, key=lambda k: V[k])
spread = V[Kmax] - V[Kmin]

print(f"V max: K = {Kmax}, V = {V[Kmax]}")
print(f"V min: K = {Kmin}, V = {V[Kmin]}")
print(f"Max arbitrage spread = {spread} = NT$ {spread * 50} / set\n")
print("Trading strategy:")
print(f"Sell {Kmax} Call @{call[Kmax]}, Buy {Kmax} Put @{put[Kmax]}")
print(f"Buy {Kmin} Call @{call[Kmin]}, Sell {Kmin} Put @{put[Kmin]}")
net = call[Kmax] - put[Kmax] - call[Kmin] + put[Kmin]
print(f"Initial net cash flow = {net:+d} pts, guaranteed receipt at expiry = {Kmax - Kmin:+d} pts")

short_syn = shortcall(ST, Kmax, call[Kmax]) + longput(ST, Kmax, put[Kmax]) # 合成放空
long_syn = longcall(ST, Kmin, call[Kmin]) + shortput(ST, Kmin, put[Kmin]) # 合成作多
total = short_syn + long_syn

plt.figure(figsize=(10, 6))
plt.plot(ST, short_syn, "r-", label=f"Synthetic Short (K = {Kmax})")
plt.plot(ST, long_syn, "b-", label=f"Synthetic Long (K = {Kmin})")
plt.plot(ST, total, "g-", lw=2.5, label=f"Combined = Fixed Profit of {spread} pts")
plt.axhline(0, color="k", ls="--", lw=0.8)
plt.title("Q3")
plt.xlabel("Settlement Price")
plt.ylabel("P&L per Set")
plt.legend()
plt.show()

print("Max and min of total:", total.max(), total.min())