
# ----------------------------------------------------------------------------------------------
# ------------------------------------- Ejercicio 1 --------------------------------------------
# ----------------------------------------------------------------------------------------------

import FileIO.load
using DelimitedFiles
using JLD2
using Images

function fileNamesFolder(folderName::String, extension::String)
    if isdir(folderName)
        files = readdir(folderName)
        ext = uppercase(extension)
        fileNames = filter(f -> endswith(uppercase(f), ".$ext"), files)
        fileRoots = first.(splitext.(fileNames))
        return fileRoots
    else
        return String[]
    end;
end;



function loadDataset(datasetName::String, datasetFolder::String;
    datasetType::DataType=Float32)
    
    datasetpath = abspath(joinpath(datasetFolder, datasetName * ".tsv"))

    if isfile(datasetpath)
        data = readdlm(datasetpath, '\t', Any, '\n')
        headers = data[1, :]
        tcol = findfirst(x -> x == "target", headers)

        rows = 2:size(data, 1)
        inputCols = setdiff(1:size(data, 2), tcol)

        X = data[rows, inputCols]
        y = data[rows, tcol]

        X = datasetType.(X)
        y = y .== 1

        return (X, y)
    else
        return nothing
    end
end;



function loadImage(imageName::String, datasetFolder::String;
    datasetType::DataType=Float32, resolution::Int=128)
    
    imagePath = abspath(joinpath(datasetFolder, imageName * ".tif"))
    println("Cargando imagen desde: ", imagePath)
    
    !isfile(imagePath) && return nothing

    return Array{datasetType}(
        Gray.(imresize(load(imagePath), (resolution, resolution)))
    )
end;


function convertImagesNCHW(imageVector::Vector{<:AbstractArray{<:Real,2}})
    imagesNCHW = Array{eltype(imageVector[1]), 4}(undef, length(imageVector), 1, size(imageVector[1],1), size(imageVector[1],2));
    for numImage in Base.OneTo(length(imageVector))
        imagesNCHW[numImage,1,:,:] .= imageVector[numImage];
    end;
    return imagesNCHW;
end;


function loadImagesNCHW(folder::String; datasetType::DataType=Float32, resolution::Int=128)
    nombres   = fileNamesFolder(folder, "tif")  
    imagenes  = [img for n in nombres for img in (loadImage(n, folder; 
                                        datasetType=datasetType, 
                                        resolution=resolution),) if img !== nothing]
    return convertImagesNCHW(imagenes) 
end




showImage(image      ::AbstractArray{<:Real,2}                                      ) = display(Gray.(image));
showImage(imagesNCHW ::AbstractArray{<:Real,4}                                      ) = display(Gray.(     hcat([imagesNCHW[ i,1,:,:] for i in 1:size(imagesNCHW ,1)]...)));
showImage(imagesNCHW1::AbstractArray{<:Real,4}, imagesNCHW2::AbstractArray{<:Real,4}) = display(Gray.(vcat(hcat([imagesNCHW1[i,1,:,:] for i in 1:size(imagesNCHW1,1)]...), hcat([imagesNCHW2[i,1,:,:] for i in 1:size(imagesNCHW2,1)]...))));



function loadMNISTDataset(folder::String; labels::AbstractArray{Int,1}=0:9, datasetType::DataType=Float32)
    ruta = abspath(joinpath(folder, "MNIST.jld2")); isfile(ruta) || return nothing
    d = JLD2.load(ruta)

    imgs_train, y_train = d["train_imgs"], Vector{Int}(d["train_labels"])
    imgs_test,  y_test  = d["test_imgs"],  Vector{Int}(d["test_labels"])

    con_resto = any(==( -1), labels)                
    etiquetas = setdiff(collect(labels), [-1])       
    mapa      = Dict(e => e for e in etiquetas)     

    procesar = function(imgs, ys)
        ys_mapeadas = con_resto ? map(y -> get(mapa, y, -1), ys) : ys
        mascara     = con_resto ? trues(length(ys_mapeadas)) : in.(ys_mapeadas, [labels])
        indices     = findall(mascara)
        imagenes_tipadas = [datasetType.(im) for im in imgs[indices]]
        X = convertImagesNCHW(imagenes_tipadas)
        return X, ys_mapeadas[indices]
    end

    Xtr, ytr = procesar(imgs_train, y_train)
    Xte, yte = procesar(imgs_test,  y_test)
    return Xtr, ytr, Xte, yte
end



function intervalDiscreteVector(data::AbstractArray{<:Real,1})
    # Ordenar los datos
    uniqueData = sort(unique(data));
    # Obtener diferencias entre elementos consecutivos
    differences = sort(diff(uniqueData));
    # Tomar la diferencia menor
    minDifference = differences[1];
    # Si todas las diferencias son multiplos exactos (valores enteros) de esa diferencia, entonces es un vector de valores discretos
    isInteger(x::Float64, tol::Float64) = abs(round(x)-x) < tol
    return all(isInteger.(differences./minDifference, 1e-3)) ? minDifference : 0.
end


function cyclicalEncoding(data::AbstractArray{<:Real,1})
    min = minimum(data)
    max = maximum(data)
    m = intervalDiscreteVector(data)
    rad = 2π.*(data .-min) ./ (max - min + m)
    senos = sin.(rad)
    cosenos = cos.(rad)
    return (senos,cosenos)
end;



function loadStreamLearningDataset(datasetFolder::String; datasetType::DataType=Float32)
    data = readdlm(joinpath(datasetFolder, "elec2_data.dat"))
    labels = readdlm(joinpath(datasetFolder, "elec2_label.dat"))

    if eltype(labels) <: AbstractString 
        targets = vec(labels.== "UP")
    else
        targets = vec(Bool.(labels))
    end

    data = data[:, setdiff(1:size(data,2), [1,4])]
    day = data[:, 1]
    senos, cosenos = cyclicalEncoding(day)
    resto = data[:, 2:end]
    inputs = hcat(senos,cosenos,resto)
    inputs = datasetType.(inputs)
    
    return (inputs, targets)

end;



# ----------------------------------------------------------------------------------------------
# ------------------------------------- Ejercicio 2 --------------------------------------------
# ----------------------------------------------------------------------------------------------

using Flux

indexOutputLayer(ann::Chain) = length(ann) - (ann[end]==softmax);

# Crea una red de clasificación sin capas ocultas (binaria con σ o multiclase con softmax)
function newClassCascadeNetwork(numInputs::Int, numOutputs::Int)
    (numInputs > 0 && numOutputs > 0) || throw(ArgumentError("numInputs y numOutputs deben ser > 0"))

    if numOutputs == 1
        return Chain(Dense(numInputs, 1, σ))
    else
        return Chain(Dense(numInputs, numOutputs, identity), softmax)
    end
end



function addClassCascadeNeuron(previousANN::Chain; transferFunction::Function=σ)
    OutLayer = previousANN[indexOutputLayer(previousANN)]
    PrevLayers = previousANN[1:(indexOutputLayer(previousANN)-1)]

    nInputs  = size(OutLayer.weight, 2)
    nOutputs = size(OutLayer.weight, 1)

    ann = Chain(
        PrevLayers...,
        SkipConnection(Dense(nInputs, 1, transferFunction),
                       (mx, x) -> vcat(x, mx)),
        Dense(nInputs + 1, nOutputs, OutLayer.σ)
    )

    NewOutLayer = ann[end]
    NewWeights = zeros(Float32, nOutputs, nInputs + 1)
    NewWeights[:, 1:nInputs] .= OutLayer.weight

    NewOutLayer.weight .= NewWeights
    NewOutLayer.bias   .= OutLayer.bias

    return ann
end

function trainClassANN!(ann::Chain, trainingDataset::Tuple{AbstractArray{<:Real,2}, AbstractArray{Bool,2}}, trainOnly2LastLayers::Bool;
    maxEpochs::Int=1000, minLoss::Real=0.0, learningRate::Real=0.001, minLossChange::Real=1e-7, lossChangeWindowSize::Int=5)
    
    X, y = trainingDataset

    # loss function
    loss(m, x, y) = Flux.Losses.binarycrossentropy(m(x), y)

    # optimizer
    opt = Flux.setup(Adam(learningRate), ann)

    # freeze layers if only the last two layers are training
    if trainOnly2LastLayers
        Flux.freeze!(opt.layers[1:(indexOutputLayer(ann)-2)])
    end

    # loss vector
    trainingLoss = Float32[]

    # initial loss
    push!(trainingLoss, Float32(loss(ann, X, y)))

    # training loop
    for epoch in 1:maxEpochs
        # save initial loss
        if epoch == 1
            push!(trainingLoss, initial_loss)
        end

        #train step 
        grads = Flux.gradient(ann) do m
            loss(m, X, y)
        end
        Flux.update!(opt, ann, grads[1])

        # compute and save actual loss
        current_loss = Float32(loss(ann, X, y))
        push!(trainingLoss, current_loss)

        # stop criteria
        if current_loss <= minLoss
            break
        end

        if length(trainingLoss) > lossChangeWindowSize
            lossWindow = trainingLoss[end-lossChangeWindowSize+1:end]
            minLossVal, maxLossVal = extrema(lossWindow)
            ratio = (maxLossVal - minLossVal) / minLossVal
            if ratio < minLossChange
                break
            end
        end
    end
    return trainingLoss
end;

function trainClassCascadeANN(maxNumNeurons::Int,
    trainingDataset::Tuple{AbstractArray{<:Real,2}, AbstractArray{Bool,2}};
    transferFunction::Function=σ,
    maxEpochs::Int=1000, minLoss::Real=0.0, learningRate::Real=0.001, minLossChange::Real=1e-7, lossChangeWindowSize::Int=5)
    
    inputs, targets = trainingDataset

    # Transposición del dataset
    inputs = transpose(inputs)
    targets = transpose(targets)

    # Conversión de los datos de entrada a float32
    inputs = Float32.(inputs)

    # Reconstrucción del Dataset
    trainingDataset = inputs, targets

    # Creación de RNA sin capas ocultas
    ann = newClassCascadeNetwork(size(inputs, 1), size(targets, 1))

    # Entrenamiento y guardado del vector de loss primera red
    global_losses = Vector{Float32}()
    train_1 = trainClassANN!(ann,trainingDataset, false;
                            maxEpochs=maxEpochs, minLoss=minLoss,
                            learningRate=learningRate,
                            minLossChange=minLossChange,
                            lossChangeWindowSize=lossChangeWindowSize)
    append!(global_losses, Float32.(train_1))

    # Bucle para ir añadiendo neuronas y entrenando la red
    for _ in 1:maxNumNeurons
        ann =  addClassCascadeNeuron(ann; transferFunction = transferFunction)
        hidden_layers = max(0, indexOutputLayer(ann) - 1)
        # Condición para congelar todas menos las dos últimas capas
        if hidden_layers > 1
            train_freeze = trainClassANN!(ann,trainingDataset,true;
                                        maxEpochs=maxEpochs,
                                        minLoss=minLoss,
                                        learningRate=learningRate,
                                        minLossChange=minLossChange,
                                        lossChangeWindowSize=lossChangeWindowSize) 
            # Condición para no añadir dos veces el último valor de los (anterior entreno, y primero del nuevo)
            if length(train_freeze) >= 2
                append!(global_losses, Float32.(train_freeze[2:end]))
            end
        end

        # Entreno final de toda la RNA
        train_full = trainClassANN!(ann,trainingDataset,false;
                                    maxEpochs=maxEpochs,
                                    minLoss=minLoss,
                                    learningRate=learningRate,
                                    minLossChange=minLossChange,
                                    lossChangeWindowSize=lossChangeWindowSize)
        if length(train_full) >= 2
            append!(global_losses, Float32.(train_full[2:end]))
        end
    end
    return ann, global_losses
end;

function trainClassCascadeANN(maxNumNeurons::Int,
    trainingDataset::  Tuple{AbstractArray{<:Real,2}, AbstractArray{Bool,1}};
    transferFunction::Function=σ,
    maxEpochs::Int=100, minLoss::Real=0.0, learningRate::Real=0.01, minLossChange::Real=1e-7, lossChangeWindowSize::Int=5)

    inputs, targets = trainingDataset
    # Conversión de vector unidimensional de targets en una matriz
    targets2D = reshape(targets, : , 1)
    
    return trainClassCascadeANN(maxNumNeurons, (inputs,targets2D);
                                transferFunction = transferFunction, 
                                maxEpochs = maxEpochs,
                                minLoss = minLoss,
                                learningRate = learningRate,
                                minLossChange = minLossChange,
                                lossChangeWindowSize = lossChangeWindowSize)
end;


# ----------------------------------------------------------------------------------------------
# ------------------------------------- Ejercicio 3 --------------------------------------------
# ----------------------------------------------------------------------------------------------

using Random

HopfieldNet = Array{Float32,2}

function trainHopfield(trainingSet::AbstractArray{<:Real,2})
    S = trainingSet
    S_transpose = transpose(trainingSet)
    N = size(S,1)
    W = (S_transpose * S) / N
    for i in 1:min(size(W,1),size(W,2))
        W[i,i] = 0
    end
    return Float32.(W)
end;

function trainHopfield(trainingSet::AbstractArray{<:Bool,2})
    S = (2 .* trainingSet) .- 1
    return trainHopfield(S)
end;
function trainHopfield(trainingSetNCHW::AbstractArray{<:Bool,4})
    N, C, H, W = size(trainingSetNCHW)
    reshaped = reshape(trainingSetNCHW, N, C*H*W)
    return trainHopfield(reshaped)
end;

function stepHopfield(ann::HopfieldNet, S::AbstractArray{<:Real,1})
    
    # convert to float32
    S32 = Float32.(S)

    # multiply the weights matrix by the input vector
    new_ann = ann * S32

    # apply the sign function to each element
    umbral = sign.(new_ann)
    umbral[umbral .== 0] .= Float32(1) # if result = 0, set it to 1
    return umbral
end;
function stepHopfield(ann::HopfieldNet, S::AbstractArray{<:Bool,1})
    
    # convert to -1, 1
    S_bin = (2 .*S) .- 1

    # call the real stepHopfield function
    S_real = stepHopfield(ann, Float32.(S_bin))

    # convert back to Bool
    return S_real .>= 0
end;


function runHopfield(ann::HopfieldNet, S::AbstractArray{<:Real,1})
    prev_S = nothing;
    prev_prev_S = nothing;
    while S!=prev_S && S!=prev_prev_S
        prev_prev_S = prev_S;
        prev_S = S;
        S = stepHopfield(ann, S);
    end;
    return S
end;
function runHopfield(ann::HopfieldNet, dataset::AbstractArray{<:Real,2})
    outputs = copy(dataset);
    for i in 1:size(dataset,1)
        outputs[i,:] .= runHopfield(ann, view(dataset, i, :));
    end;
    return outputs;
end;
function runHopfield(ann::HopfieldNet, datasetNCHW::AbstractArray{<:Real,4})
    outputs = runHopfield(ann, reshape(datasetNCHW, size(datasetNCHW,1), size(datasetNCHW,3)*size(datasetNCHW,4)));
    return reshape(outputs, size(datasetNCHW,1), 1, size(datasetNCHW,3), size(datasetNCHW,4));
end;

function addNoise(datasetNCHW::AbstractArray{<:Bool,4}, ratioNoise::Real)
    datasetcopy = copy(datasetNCHW)
    num_pixels = length(datasetcopy)

    # Número de píxeles a los que meterle ruido
    num_noisy = Int(round(num_pixels * ratioNoise))

    # Indicees aleatorios a los que se les aplicará el ruido
    indices = shuffle(1:num_pixels)[1:num_noisy];
    # invertir esos píxeles
    datasetcopy[indices] .= .!datasetcopy[indices]
    
    return datasetcopy
end;

function cropImages(datasetNCHW::AbstractArray{<:Bool,4}, ratioCrop::Real)
    
    # copy the dataset
    images = copy(datasetNCHW)

    # get dimensions
    N, C, H, W = size(images)

    # calculate first column to crop
    column = floor(Int, (1 - ratioCrop) * W) + 1

    # set to false the cropped part
    images[:,:,:,column:end] .= false

    return images
end;

# Generar imágenes aleatorias en formato NCHW con valores booleanos
function randomImages(numImages::Int, resolution::Int)
    rand(Bool, numImages, 1, resolution, resolution)
end


function averageMNISTImages(imageArray::AbstractArray{<:Real,4}, labelArray::AbstractArray{Int,1})
    labels = unique(labelArray)
    nLabels = length(labels)
    C, H, W = size(imageArray, 2), size(imageArray, 3), size(imageArray, 4)

    templateImages = zeros(Float32, nLabels, C, H, W)
    outLabels = zeros(Int, nLabels)

    for idx in 1:nLabels
        digit = labels[idx]
        avgImage = dropdims(mean(imageArray[labelArray .== digit, 1, :, :], dims=1), dims=1)
        templateImages[idx, 1, :, :] .= avgImage
        outLabels[idx] = digit
    end

    return (templateImages, outLabels)
end;


function classifyMNISTImages(imageArray::AbstractArray{<:Bool,4},
                             templateInputs::AbstractArray{<:Bool,4},
                             templateLabels::AbstractArray{Int,1})
    N, _, H, W = size(imageArray)
    T = size(templateInputs, 1)
    @assert T == length(templateLabels)

    imgs_flat  = reshape(imageArray,     N, H*W)
    temps_flat = reshape(templateInputs, T, H*W)

    out = Vector{Int}(undef, N)
    for n in 1:N
        x = @view imgs_flat[n, :]

        t_exact = findfirst(t -> all(x .== @view temps_flat[t, :]), 1:T)
        if t_exact !== nothing
            out[n] = templateLabels[t_exact]
        else
            sims = vec(sum(x .== temps_flat; dims=2))  
            t_best = argmax(sims)                     
            out[n] = templateLabels[t_best]
        end
    end
    return out
end






function calculateMNISTAccuracies(datasetFolder::String, labels::AbstractArray{Int,1}, threshold::Real)
    trainImgs, trainLabels, testImgs, testLabels = loadMNISTDataset(datasetFolder; labels=labels, datasetType=Float32)
    protoImgs, protoLabels = averageMNISTImages(trainImgs, trainLabels)

    trainBin = trainImgs .>= threshold
    testBin = testImgs .>= threshold
    protoBin = protoImgs .>= threshold

    hopfieldNet = trainHopfield(protoBin)
    trainRestored = runHopfield(hopfieldNet, trainBin)
    testRestored = runHopfield(hopfieldNet, testBin)
    
    trainPred = classifyMNISTImages(trainRestored, protoBin, protoLabels)
    testPred = classifyMNISTImages(testRestored, protoBin, protoLabels)

    accTrain = mean(trainPred .== trainLabels)
    accTest = mean(testPred .== testLabels)

    return (accTrain, accTest)
end;
