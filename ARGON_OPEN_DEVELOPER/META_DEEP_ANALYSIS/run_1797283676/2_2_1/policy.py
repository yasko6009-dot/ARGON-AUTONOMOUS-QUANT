def decide(z):
    s = (-3) * z[23] + (1) * z[29]
    return 1 if s >= 200 else (-1 if s <= -200 else 0)
