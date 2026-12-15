def decide(z):
    s = (1) * z[4] + (1) * z[3]
    return 1 if s >= 100 else (-1 if s <= -100 else 0)
