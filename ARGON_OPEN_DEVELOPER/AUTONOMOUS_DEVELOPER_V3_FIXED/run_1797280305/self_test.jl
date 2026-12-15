formula_0(x0) = (big"1" // big"2") * big(x0)^1 + (big"1" // big"4")

@assert formula_0(big"3") == (big"7" // big"4")
formula_1(x0) = (big"1" // big"3") * big(x0)^1

@assert formula_1(big"5") == (big"5" // big"3")
formula_2(x0) = (big"1" // big"10") * big(x0)^1 + (big"1" // big"5")

@assert formula_2(big"3") == (big"1" // big"2")
formula_3(x0, x1) = (big"1" // big"2") * big(x0)^2 + (big"1" // big"1") * big(x0)^1 * big(x1)^1 + (big"1" // big"2") * big(x1)^2

@assert formula_3(big"2", big"3") == (big"25" // big"2")
formula_4(x0) = (big"-1" // big"2") * big(x0)^1

@assert formula_4(big"7") == (big"-7" // big"2")
formula_5(x0) = (big"0" // big"1")

@assert formula_5(big"7") == (big"0" // big"1")
println("JULIA_SELF_TEST_PASS")