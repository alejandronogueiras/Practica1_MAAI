# ----------------------------------------------------------------------------------------------
# ------------------------------------- Ejercicio 4 --------------------------------------------
# ----------------------------------------------------------------------------------------------

# using ScikitLearn: @sk_import, fit!, predict
# @sk_import svm: SVC

using MLJ, LIBSVM, MLJLIBSVMInterface
SVMClassifier = MLJ.@load SVC pkg=LIBSVM verbosity=0
import Main.predict
predict(model, inputs::AbstractArray) = MLJ.predict(model, MLJ.table(inputs));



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
    #
    # Codigo a desarrollar
    #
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
    fit!(mach)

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
    #
    # Codigo a desarrollar
    #
end;

function addBatch!(memory::Batch, newBatch::Batch)
    #
    # Codigo a desarrollar
    #
end;

function streamLearning_SVM(datasetFolder::String, windowSize::Int, batchSize::Int, kernel::String, C::Real;
    degree::Real=1, gamma::Real=2, coef0::Real=0.)
    #
    # Codigo a desarrollar
    #
end;

function streamLearning_ISVM(datasetFolder::String, windowSize::Int, batchSize::Int, kernel::String, C::Real;
    degree::Real=1, gamma::Real=2, coef0::Real=0.)
    #
    # Codigo a desarrollar
    #
end;

function euclideanDistances(dataset::Batch, instance::AbstractArray{<:Real,1})
    #
    # Codigo a desarrollar
    #
end;

function nearestElements(dataset::Batch, instance::AbstractArray{<:Real,1}, k::Int)
    #
    # Codigo a desarrollar
    #
end;

function predictKNN(dataset::Batch, instance::AbstractArray{<:Real,1}, k::Int)
    #
    # Codigo a desarrollar
    #
end;

function predictKNN(dataset::Batch, instances::AbstractArray{<:Real,2}, k::Int)
    #
    # Codigo a desarrollar
    #
end;

function streamLearning_KNN(datasetFolder::String, windowSize::Int, batchSize::Int, k::Int)
    #
    # Codigo a desarrollar
    #
end;




# ----------------------------------------------------------------------------------------------
# ------------------------------------- Ejercicio 6 --------------------------------------------
# ----------------------------------------------------------------------------------------------


function predictKNN_SVM(dataset::Batch, instance::AbstractArray{<:Real,1}, k::Int, C::Real)
    #
    # Codigo a desarrollar
    #
end;

function predictKNN_SVM(dataset::Batch, instances::AbstractArray{<:Real,2}, k::Int, C::Real)
    #
    # Codigo a desarrollar
    #
end;
