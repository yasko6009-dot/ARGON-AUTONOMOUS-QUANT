using JSON3
using Statistics
using LinearAlgebra
using Optim
using Distributions
using SymbolicRegression

const NF = 10
const MIN_TRADES_TRAIN = 30
const MIN_TRADES_VALID = 12

finitefloat(x) = isfinite(Float64(x)) ? Float64(x) : 0.0
field(row, name, default=0.0) = haskey(row, name) ? finitefloat(row[name]) : default

function score(pred, rows, indices, threshold)
    selected = NamedTuple[]
    longs = 0
    shorts = 0
    for i in indices
        p = pred[i]
        side = p > threshold ? 1 : p < -threshold ? -1 : 0
        side == 0 && continue
        longs += side == 1
        shorts += side == -1
        row = rows[i]
        base = field(row, side == 1 ? "long_base_bps" : "short_base_bps")
        stress = field(row, side == 1 ? "long_stress_bps" : "short_stress_bps")
        push!(selected, (; ts=field(row, "ts"), symbol=String(row["symbol"]), side, base, stress))
    end
    isempty(selected) && return (; trades=0, base=0.0, stress=0.0, pf=0.0,
                                  dd=0.0, without_best=0.0, symbols=0, cohorts=0,
                                  positive_cohorts=0, long_fraction=0.0, mean_stress=0.0)
    base = getfield.(selected, :base)
    stress = getfield.(selected, :stress)
    wins = sum(filter(>(0.0), stress); init=0.0)
    losses = -sum(filter(<(0.0), stress); init=0.0)
    sorted = sort(selected; by=x -> x.ts)
    equity = 0.0
    peak = 0.0
    dd = 0.0
    for row in sorted
        equity += row.stress
        peak = max(peak, equity)
        dd = max(dd, peak - equity)
    end
    cohorts = Dict{Int,Float64}()
    for row in selected
        cohort = floor(Int, row.ts / 3600)
        cohorts[cohort] = get(cohorts, cohort, 0.0) + row.stress
    end
    block_returns = collect(values(cohorts))
    positive_blocks = count(>(0.0), block_returns)
    block_p_value = isempty(block_returns) ? 1.0 :
        ccdf(Binomial(length(block_returns), 0.5), positive_blocks - 1)
    largest = maximum(stress)
    return (;
        trades=length(selected),
        base=sum(base),
        stress=sum(stress),
        pf=losses > 0 ? wins / losses : wins > 0 ? 1.0e6 : 0.0,
        dd,
        without_best=sum(stress) - largest,
        symbols=length(unique(getfield.(selected, :symbol))),
        cohorts=length(cohorts),
        positive_cohorts=count(>(0.0), values(cohorts)),
        block_p_value,
        long_fraction=longs / length(selected),
        mean_stress=mean(stress),
    )
end

function score_candidate(candidate, rows, train_indices, valid_indices)
    pred = Float64.(candidate["predictions"])
    length(pred) == length(rows) || return nothing
    usable = [abs(pred[i]) for i in train_indices if isfinite(pred[i])]
    isempty(usable) && return nothing
    thresholds = unique!(sort!(vcat(0.0, [quantile(usable, p) for p in 0.1:0.1:0.9])))
    best = nothing
    best_score = -Inf
    for threshold in thresholds
        training = score(pred, rows, train_indices, threshold)
        training.trades >= MIN_TRADES_TRAIN || continue
        training.long_fraction >= 0.1 && training.long_fraction <= 0.9 || continue
        training.stress > 0 && training.without_best > 0 || continue
        validation = score(pred, rows, valid_indices, threshold)
        validation.trades >= MIN_TRADES_VALID || continue
        validation.long_fraction >= 0.1 && validation.long_fraction <= 0.9 || continue
        validation.symbols >= 3 && validation.cohorts >= 3 || continue
        validation.base > 0 && validation.stress > 0 || continue
        validation.pf > 1.3 && validation.without_best > 0 || continue
        validation.positive_cohorts >= 2 || continue
        objective = validation.mean_stress - 0.25 * validation.dd / validation.trades
        if objective > best_score
            best_score = objective
            best = (; id=String(candidate["id"]), threshold, training, validation, objective)
        end
    end
    return best
end

function select(req)
    rows = req["rows"]
    n = length(rows)
    n >= 80 || return (; status="INSUFFICIENT_LABELS", labels=n, candidate_count=length(req["candidates"]))
    ordered = sortperm(1:n; by=i -> field(rows[i], "ts"))
    times = field.(rows, "ts")
    cutoff = quantile(times, 0.7)
    train_indices = filter(i -> times[i] < cutoff, ordered)
    valid_indices = filter(i -> times[i] >= cutoff, ordered)
    length(train_indices) >= MIN_TRADES_TRAIN || return (; status="INSUFFICIENT_TRAIN", labels=n)
    results = Vector{Any}(undef, length(req["candidates"]))
    Threads.@threads :dynamic for j in eachindex(req["candidates"])
        results[j] = score_candidate(req["candidates"][j], rows, train_indices, valid_indices)
    end
    tested = length(req["candidates"])
    pvalues = [
        isnothing(result) ? 1.0 : result.validation.block_p_value
        for result in results
    ]
    ordered_p = sortperm(pvalues)
    accepted = Set{Int}()
    adjusted_p = zeros(Float64, tested)
    running_adjusted = 0.0
    for (rank, index) in enumerate(ordered_p)
        running_adjusted = max(
            running_adjusted,
            min(1.0, pvalues[index] * (tested - rank + 1)),
        )
        adjusted_p[index] = running_adjusted
        adjusted_p[index] <= 0.05 && push!(accepted, index)
    end
    qualified = [
        merge(results[i], (; holm_adjusted_p_value=adjusted_p[i]))
        for i in eachindex(results) if i in accepted && !isnothing(results[i])
    ]
    sort!(qualified; by=x -> -x.objective)
    if isempty(qualified)
        return (; status="NO_QUALIFIED_CANDIDATE", labels=n, candidates=length(req["candidates"]),
                train_rows=length(train_indices), validation_rows=length(valid_indices),
                multiplicity_method="Holm-Bonferroni, one-sided sign test over hourly blocks")
    end
    champion = first(qualified)
    return (; status="SELECTED", labels=n, candidates=length(req["candidates"]),
            train_rows=length(train_indices), validation_rows=length(valid_indices),
            champion, top=qualified[1:min(5, length(qualified))])
end

function evolve(req)
    rows = req["rows"]
    length(rows) >= 300 || return (; status="INSUFFICIENT_LABELS", equations=String[])
    usable = filter(row -> haskey(row, "features") && haskey(row, "directional_bps"), rows)
    length(usable) >= 300 || return (; status="INSUFFICIENT_FEATURE_ROWS", equations=String[])
    X = Matrix{Float64}(undef, NF, length(usable))
    y = Vector{Float64}(undef, length(usable))
    for (j, row) in enumerate(usable)
        length(row["features"]) == NF || continue
        X[:, j] = finitefloat.(row["features"])
        y[j] = field(row, "directional_bps")
    end
    all(isfinite, X) && all(isfinite, y) || return (; status="NONFINITE_INPUT", equations=String[])
    options = SymbolicRegression.Options(
        binary_operators=(+, -, *),
        unary_operators=(tanh,),
        populations=4,
        population_size=32,
        maxsize=10,
        parsimony=0.01,
    )
    hof = equation_search(
        X,
        y;
        niterations=2,
        options,
        variable_names=["x$i" for i in 1:NF],
        parallelism=:multithreading,
        progress=false,
        verbosity=0,
    )
    equations = String[]
    for member in hof.members[hof.exists]
        rendered = string(member)
        match_result = match(r"tree = \((.*)\), loss = ", rendered)
        match_result === nothing || push!(equations, String(match_result.captures[1]))
    end
    return (; status="SEARCH_COMPLETE", equations=unique(equations), observations=length(usable))
end

function respond(request)
    kind = String(request["kind"])
    kind == "select" && return select(request)
    kind == "evolve" && return evolve(request)
    kind == "ping" && return (; status="READY", julia=string(VERSION), threads=Threads.nthreads())
    kind == "shutdown" && return (; status="SHUTTING_DOWN")
    return (; status="ERROR", error="unknown request kind: $kind")
end

for line in eachline(stdin)
    try
        request = JSON3.read(line)
        response = respond(request)
        println(JSON3.write(response))
        get(request, "kind", "") == "shutdown" && break
    catch error
        println(JSON3.write((; status="ERROR", error=sprint(showerror, error))))
    end
    flush(stdout)
end
