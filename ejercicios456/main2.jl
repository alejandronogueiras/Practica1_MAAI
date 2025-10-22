# ----------------------------------------------------------------------------------------------
# ------------------------------------- Ejercicio 4 --------------------------------------------
# ----------------------------------------------------------------------------------------------
# using ScikitLearn: @sk_import, fit!, predict
# @sk_import svm: SVC

using MLJ, LIBSVM, MLJLIBSVMInterface
SVMClassifier = MLJ.@load SVC pkg=LIBSVM verbosity=0
import Main.predict
predict(model, inputs::AbstractArray) = (outputs = MLJ.predict(model, MLJ.table(inputs)); return levels(outputs)[int(outputs)]; )


using Base.Iterators
using StatsBase

Batch = Tuple{AbstractArray{<:Real,2}, AbstractArray{<:Any,1}}



function batchInputs(batch::Batch)
    inputs, _ = batch
    return inputs
end

function batchTargets(batch::Batch)
    _, targets = batch
    return targets
end

function batchLength(batch::Batch)
    inputs, _ = batch
    return size(inputs, 1)
end

function selectInstances(batch::Batch, indices::Any)
    inputs, targets = batch
    return (inputs[indices, :], targets[indices])
end


function joinBatches(batch1::Batch, batch2::Batch)
    #extraer inputs y targets
    inputs1, targets1 = batch1
    inputs2, targets2 = batch2
    
    #concatear entradas y salidas
    joinedInputs = vcat(inputs1, inputs2)
    joinedTargets = vcat(targets1, targets2)

    #devolver batch unido
    return (joinedInputs, joinedTargets)
end;


function divideBatches(dataset::Batch, batchSize::Int; shuffleRows::Bool=false)
    numInstancias = batchLength(dataset)
    indices = shuffleRows ? Random.shuffle(1:numInstancias) : collect(1:numInstancias)
    
    partitions = collect(Base.Iterators.partition(indices, batchSize))
    return [selectInstances(dataset, p) for p in partitions]
end;

function trainSVM(dataset::Batch, kernel::String, C::Real;
    degree::Real=1, gamma::Real=2, coef0::Real=0.,
    supportVectors::Batch=( Array{eltype(dataset[1]),2}(undef,0,size(dataset[1],2)) , Array{eltype(dataset[2]),1}(undef,0) ) )

    mergedData = joinBatches(supportVectors, dataset)
    
    model = SVMClassifier(
        kernel = kernel == "linear"  ? LIBSVM.Kernel.Linear :
                 kernel == "rbf"     ? LIBSVM.Kernel.RadialBasis :
                 kernel == "poly"    ? LIBSVM.Kernel.Polynomial :
                 kernel == "sigmoid" ? LIBSVM.Kernel.Sigmoid : nothing,
        cost   = Float64(C),
        gamma  = Float64(gamma),
        degree = Int32(degree),
        coef0  = Float64(coef0)
    )

    mach = machine(model,
                         MLJ.table(batchInputs(mergedData)),
                         categorical(batchTargets(mergedData)))
    MLJ.fit!(mach)

    allSupportIdx = sort(mach.fitresult[1].SVs.indices)

    nOldSupports = batchLength(supportVectors)
    oldSupportIdx = allSupportIdx[allSupportIdx .<= nOldSupports]
    newSupportIdx = allSupportIdx[allSupportIdx .> nOldSupports] .- nOldSupports

    prevSupportBatch = selectInstances(supportVectors, oldSupportIdx)
    currSupportBatch = selectInstances(dataset, newSupportIdx)

    updatedSupportVectors = joinBatches(prevSupportBatch, currSupportBatch)

    return (mach, updatedSupportVectors, (oldSupportIdx, newSupportIdx))
end



function trainSVM(batches::AbstractArray{<:Batch,1}, kernel::String, C::Real;
    degree::Real=1, gamma::Real=2, coef0::Real=0.)
    
    currentSupportVectors = (Array{eltype(batches[1][1]),2}(undef,0,size(batches[1][1],2)),
                      Array{eltype(batches[1][2]),1}(undef,0))
    finalModel = nothing

    for currentBatch in batches
        (finalModel, updatedSupportVectors, _) = trainSVM(currentBatch, kernel, C;
                                                          degree=degree, gamma=gamma, coef0=coef0,
                                                          supportVectors=currentSupportVectors)
        currentSupportVectors = updatedSupportVectors
    end

    return finalModel
end




# ----------------------------------------------------------------------------------------------
# ------------------------------------- Ejercicio 5 --------------------------------------------
# ----------------------------------------------------------------------------------------------


function initializeStreamLearningData(datasetFolder::String, windowSize::Int, batchSize::Int)
    dataset = loadStreamLearningDataset(datasetFolder)
    memory = selectInstances(dataset, 1:windowSize)
    num_instances = batchLength(dataset)
    streamData = selectInstances(dataset, windowSize + 1:num_instances)
    streamBatches = divideBatches(streamData, batchSize)
    return (memory, streamBatches)
end;

function addBatch!(memory::Batch, newBatch::Batch)
    mem_inputs, mem_targets = memory
    new_inputs, new_targets = newBatch

    n_mem = batchLength(memory)
    n_new= batchLength(newBatch)

    mem_inputs[1:n_mem - n_new, :] .= mem_inputs[n_new+1:end, :]
    mem_targets[1:n_mem - n_new]   .= mem_targets[n_new+1:end]

    mem_inputs[n_mem - n_new + 1:end, :] .= new_inputs
    mem_targets[n_mem - n_new + 1:end]   .= new_targets

    return nothing
end;

function streamLearning_SVM(folder::String, window::Int, bsize::Int,
                            kernel::String, C::Real; degree::Real=1, gamma::Real=2, coef0::Real=0.)
    memory, batches = initializeStreamLearningData(folder, window, bsize)
    model, _, _ = trainSVM(memory, kernel, C; degree=degree, gamma=gamma, coef0=coef0)

    acc = Vector{Float64}(undef, length(batches))
    for (i, b) in enumerate(batches)
        X, y = batchInputs(b), batchTargets(b)
        ŷ = predict(model, X)
        acc[i] = mean(ŷ .== y)

        addBatch!(memory, b)
        model, _, _ = trainSVM(memory, kernel, C; degree=degree, gamma=gamma, coef0=coef0)
    end
    acc
end


function streamLearning_ISVM(folder::String, window::Int, bsize::Int,
                             kernel::String, C::Real; degree::Real=1, gamma::Real=2, coef0::Real=0.)
    firstBatch, batches = initializeStreamLearningData(folder, bsize, bsize)
    model, SVs, svIdxs = trainSVM(firstBatch, kernel, C; degree=degree, gamma=gamma, coef0=coef0)

    N0 = batchLength(firstBatch)
    ages_full_first = collect(N0:-1:1)
    sv_ages = (isempty(SVs[1]) ? Int[] : ages_full_first[svIdxs[2]])

    acc = Vector{Float64}(undef, length(batches))
    for (i, b) in enumerate(batches)
        X, y = batchInputs(b), batchTargets(b)
        acc[i] = mean(predict(model, X) .== y)

        Ni = batchLength(b)
        sv_ages .+= Ni

        if !isempty(SVs[1])
            keep = sv_ages .<= window
            keep_inds = findall(keep)
            SVs     = selectInstances(SVs, keep_inds)
            sv_ages = sv_ages[keep_inds]
        end

        model, newSVs, newIdxs = trainSVM(b, kernel, C;
                                          degree=degree, gamma=gamma, coef0=coef0,
                                          supportVectors=SVs)

        kept_old   = selectInstances(SVs, newIdxs[1])
        kept_batch = selectInstances(b,   newIdxs[2])
        SVs = joinBatches(kept_old, kept_batch)

        old_ages  = sv_ages[newIdxs[1]]
        ages_now  = collect(Ni:-1:1)
        new_ages  = ages_now[newIdxs[2]]
        sv_ages   = vcat(old_ages, new_ages)
    end
    acc
end

function euclideanDistances(dataset::Batch, instance::AbstractArray{<:Real,1})
    X = batchInputs(dataset)
    # calcular distancias euclideas
    distances = sqrt.(sum((X .- instance').^2, dims=2))
    # devolver vector de distancias
    return vec(distances)
end;

function nearestElements(dataset::Batch, instance::AbstractArray{<:Real,1}, k::Int)
    # calcular distancias
    distances = euclideanDistances(dataset, instance)
    # indices de los k vecinos mas cercanos
    nearest_index = partialsortperm(distances, 1:k)

    return selectInstances(dataset, nearest_index)
end;

function predictKNN(dataset::Batch, instance::AbstractArray{<:Real,1}, k::Int)
    
    neighbors = nearestElements(dataset, instance, k)
    labels = batchTargets(neighbors)
    pred = mode(labels)
    return pred

end;

function predictKNN(dataset::Batch, instances::AbstractArray{<:Real,2}, k::Int)
    [predictKNN(dataset, instance, k) for instance in eachrow(instances)]
end;


function streamLearning_KNN(datasetFolder::String, windowSize::Int, batchSize::Int, k::Int)
    
    memory, batches = initializeStreamLearningData(datasetFolder, windowSize, batchSize)
    acc = Vector{Float64}(undef, length(batches))

    for (i,b) in enumerate(batches)
        X, y = batchInputs(b), batchTargets(b)
        acc[i] = mean(predictKNN(memory, X, k) .== y)
        addBatch!(memory, b)
    end
    return acc 
end;




# ----------------------------------------------------------------------------------------------
# ------------------------------------- Ejercicio 6 --------------------------------------------
# ----------------------------------------------------------------------------------------------


function predictKNN_SVM(dataset::Batch, instance::AbstractArray{<:Real,1}, k::Int, C::Real)
    local_batch = nearestElements(dataset, instance, k)
    labels = batchTargets(local_batch)
    u = unique(labels)
    if length(u) == 1
        return u[1]
    end
    model = SVMClassifier(kernel = LIBSVM.Kernel.Linear, cost = Float64(C))
    mach = machine(
        model, 
        MLJ.table(batchInputs(local_batch)),
        categorical(batchTargets(local_batch))
    )
    MLJ.fit!(mach)
    x_reshaped = reshape(instance, 1, :)
    y_predict = predict(mach, x_reshaped)
    return y_predict[1]
end;


function predictKNN_SVM(dataset::Batch, instances::AbstractArray{<:Real,2}, k::Int, C::Real)
    [predictKNN_SVM(dataset, instance, k, C) for instance in eachrow(instances)]
end;
