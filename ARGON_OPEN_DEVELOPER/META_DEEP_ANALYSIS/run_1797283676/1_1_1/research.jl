
using Random
const Model = NTuple{5,Int}
function loadrows(path)
    rows = [parse.(Float64, split(x, '\t')) for x in eachline(path) if !isempty(strip(x))]
    isempty(rows) && error("EMPTY_DATA")
    return permutedims(hcat(rows...))
end
function score(data, m::Model)
    i,j,a,b,t = m
    active = Dict{Int,Float64}()
    n = 0; base = 0.0; stress = 0.0; gain = 0.0; loss = 0.0; best = 0.0
    for k in axes(data,1)
        ts = data[k,1]; due = data[k,2]; sym = Int(data[k,3])
        for s in collect(keys(active))
            if active[s] <= ts; delete!(active,s); end
        end
        if haskey(active,sym) || length(active)>=3; continue; end
        signal = a*data[k,7+i] + b*data[k,7+j]
        side = signal>=t ? 1 : signal<=-t ? -1 : 0
        if side==0; continue; end
        p = data[k,side==1 ? 4 : 5]; q = data[k,side==1 ? 6 : 7]
        n += 1; base += p; stress += q
        gain += max(q,0); loss += max(-q,0); best=max(best,q)
        active[sym]=due
    end
    return (;n,base,stress,gain,loss,best)
end
function immigrant(rng,D)::Model
    return (rand(rng,1:D),rand(rng,1:D),rand(rng,-3:3),rand(rng,-3:3),rand(rng,[5,10,20,30,50,75,100,150,200]))
end
function point(rng,m::Model,D)::Model
    v=collect(m); k=rand(rng,1:5)
    v[k]=k<=2 ? rand(rng,1:D) : k<=4 ? rand(rng,-3:3) : rand(rng,[5,10,20,30,50,75,100,150,200])
    return Tuple(v)
end

function objective(r)
    r.n==0 && return -1e15
    return min(r.base,r.stress) - r.best - 0.25*r.loss - 10.0*max(0,20-r.n)
end
function parent(rng,elite,ranked,archive)
    pool = rand(rng,ranked[1:min(100,length(ranked))],4)
    return pool[argmax([objective(archive[m]) for m in pool])]
end
function propose(rng,p,D,elite,ranked,archive)::Model
    q=parent(rng,elite,ranked,archive)
    child=ntuple(k->rand(rng,Bool) ? p[k] : q[k],5)
    return point(rng,child,D)
end

function main()
    train=loadrows(ARGS[1]); D=size(train,2)-7
    D>0 || error("NO_FEATURES")
    rng=MersenneTwister(parse(Int,ARGS[2]))
    pop=Model[immigrant(rng,D) for _ in 1:160]
    archive=Dict{Model,NamedTuple}()
    ranked=Model[]
    for gen in 1:20
        for m in unique(pop)
            if !haskey(archive,m); archive[m]=score(train,m); end
        end
        ranked=sort!(collect(keys(archive));by=m->(-objective(archive[m]),m))
        elite=ranked[1:min(24,length(ranked))]
        pop=copy(elite)
        while length(pop)<160
            p=parent(rng,elite,ranked,archive)
            push!(pop,propose(rng,p,D,elite,ranked,archive))
        end
        best=archive[first(ranked)]
        println("GEN ",gen," UNIQUE ",length(archive)," STRESS ",best.stress," TRADES ",best.n)
    end
    m=first(ranked); r=archive[m]
    if r.n==0; println("NO_SIGNAL"); return; end
    println("SELECTED\t",join(m,"\t"))
end
main()
