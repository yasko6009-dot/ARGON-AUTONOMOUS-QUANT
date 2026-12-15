using Random

seed = rand(RandomDevice(), UInt32)
rng = MersenneTwister(seed)
println("EVOLUTION_SEED:", seed)

function loadrows(path)
    lines = readlines(path)
    data = [parse.(Float64, split(x, '\t')) for x in lines]
    return permutedims(hcat(data...))
end

train = loadrows(ARGS[1])
valid = loadrows(ARGS[2])

D = size(train, 2) - 7

function score(data, model)
    i, j, a, b, threshold = model

    active = Dict{Int,Float64}()

    base = 0.0
    stress = 0.0
    wins = 0.0
    losses = 0.0
    n = 0
    best = -Inf

    markets = Set{Int}()
    blocks = Set{Int}()

    for k in axes(data, 1)
        ts = data[k,1]
        exit_ts = data[k,2]
        symbol = Int(data[k,3])

        for s in collect(keys(active))
            if active[s] <= ts
                delete!(active, s)
            end
        end

        if haskey(active, symbol) || length(active) >= 3
            continue
        end

        signal = a*data[k,7+i] + b*data[k,7+j]

        side = signal >= threshold ? 1 :
               signal <= -threshold ? -1 : 0

        side == 0 && continue

        p = side == 1 ? data[k,4] : data[k,5]
        q = side == 1 ? data[k,6] : data[k,7]

        base += p
        stress += q
        wins += max(q, 0)
        losses += max(-q, 0)
        best = max(best, q)

        active[symbol] = exit_ts

        push!(markets, symbol)
        push!(blocks, floor(Int, ts/300))

        n += 1
    end

    pf = losses > 0 ? wins/losses : wins > 0 ? Inf : 0.0

    return (
        n=n,
        base=base,
        stress=stress,
        pf=pf,
        best_removed=stress-best,
        markets=length(markets),
        blocks=length(blocks)
    )
end

function objective(r)
    r.n == 0 && return -1e15
    return r.stress - 10.0*max(0,20-r.n)
end

function mutate(model)
    v = collect(model)
    k = rand(rng, 1:5)

    if k <= 2
        v[k] = rand(rng, 1:D)
    elseif k <= 4
        v[k] = rand(rng, [-3,-2,-1,0,1,2,3])
    else
        v[k] = rand(rng, [5,10,20,30,50,75,100,150])
    end

    return Tuple(v)
end

function evolutionary_main()

population = [
    (
        rand(rng,1:D),
        rand(rng,1:D),
        rand(rng,[-2,-1,1,2]),
        rand(rng,[-2,-1,0,1,2]),
        rand(rng,[5,10,20,30,50,75,100])
    )
    for _ in 1:200
]

archive = Dict()

for generation in 1:20

    for model in unique(population)
        if !haskey(archive, model)
            archive[model] = score(train, model)
        end
    end

    ranked = sort(
        collect(keys(archive));
        by=m -> -objective(archive[m])
    )

    elite = ranked[1:min(30,length(ranked))]
    population = copy(elite)

    while length(population) < 200
        push!(population, mutate(rand(rng,elite)))
    end

    best = archive[first(elite)]

    println(
        "GENERATION ", generation,
        " MODELS ", length(archive),
        " TRAIN_STRESS_BPS ", round(best.stress,digits=3),
        " TRADES ", best.n,
        " FITNESS ", round(objective(best),digits=3)
    )
end

ranked = sort(
    collect(keys(archive));
    by=m -> -objective(archive[m])
)

qualified = []
exploratory = []

for model in ranked[1:min(30,length(ranked))]

    t = archive[model]
    v = score(valid,model)

    v.n < 20 && continue

    push!(exploratory, (model,t,v))

    if t.base > 0 &&
       t.stress > 0 &&
       v.base > 0 &&
       v.stress > 0 &&
       v.pf > 1.20 &&
       v.best_removed > 0 &&
       v.markets >= 3 &&
       v.blocks >= 2

        push!(qualified, (model,t,v))
    end
end


println("QUALIFIED_MODELS:", length(qualified))
println("CALIBRATION_TESTABLE:", length(exploratory))
println("TRAIN_SPAN_SECONDS:", maximum(train[:,1])-minimum(train[:,1]))
println("VALIDATION_SPAN_SECONDS:", maximum(valid[:,1])-minimum(valid[:,1]))

if !isempty(qualified)
    sort!(qualified; by=x -> -x[3].stress)
    model,t,v = first(qualified)
    status = "CALIBRATION_PASS"
else
    research = [
        m for m in ranked if archive[m].n > 0
    ]

    if isempty(research)
        println("NO_SIGNAL_GENERATING_MODEL")
        exit()
    end

    model = first(research)
    t = archive[model]
    v = score(valid,model)

    status = "EXPLORATORY"

    println("EXPLORATORY_MODEL_SELECTED")
    println("TRAIN_TRADES:", t.n)
    println("VALIDATION_TRADES:", v.n)
    println("VALIDATION_STRESS:", v.stress)
end

println(
    "SELECTED\t",
    join(model,"\t"), "\t",
    status,"\t",
    t.stress,"\t",
    v.stress,"\t",
    v.n,"\t",
    v.pf
)

end

evolutionary_main()
