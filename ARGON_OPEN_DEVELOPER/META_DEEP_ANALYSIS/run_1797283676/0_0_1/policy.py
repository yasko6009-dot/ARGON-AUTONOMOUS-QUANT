def decide(z):
    s = (-2) * z[10] + (2) * z[4]
    return 1 if s >= 200 else (-1 if s <= -200 else 0)
