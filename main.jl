
# ----------------------------------------------------------------------------------------------
# ------------------------------------- Ejercicio 1 --------------------------------------------
# ----------------------------------------------------------------------------------------------

import FileIO.load
using DelimitedFiles
using JLD2
using Images

function fileNamesFolder(folderName::String, extension::String)
    # Comprueba si la carpeta existe
    if isdir(folderName)
        files = readdir(folderName)
        ext = uppercase(extension)
        # Filtra solo los archivos cuya extensión coincide
        fileNames = filter(f -> endswith(uppercase(f), ".$ext"), files)
        # Separa cada nombre y se queda solo con la raíz
        fileRoots = first.(splitext.(fileNames))
        return fileRoots
    else
        # Devuelve un vector vacío 
        return String[]
    end;
end;



function loadDataset(datasetName::String, datasetFolder::String;
    datasetType::DataType=Float32)
    
    # Construye la ruta absoluta del dataset 
    datasetpath = abspath(joinpath(datasetFolder, datasetName * ".tsv"))

    if isfile(datasetpath)
        # Lee el archivo delimitado por tabuladores 
        data = readdlm(datasetpath, '\t', Any, '\n')
        # Cabecera/ Primera fila del dataset
        headers = data[1, :]
        # Guarda el índice de la columna target
        tcol = findfirst(x -> x == "target", headers)

        # Filas sin contar la cabecera
        rows = 2:size(data, 1)
        # Columnas sin contar target
        inputCols = setdiff(1:size(data, 2), tcol)

        # Entradas y Salidas
        X = data[rows, inputCols]
        y = data[rows, tcol]

        # Conversión de tipos
        X = datasetType.(X)
        y = y .== 1

        return (X, y)
    else
        return nothing
    end
end;



function loadImage(imageName::String, datasetFolder::String;
    datasetType::DataType=Float32, resolution::Int=128)
    
    # Construir ruta de la imagen
    imagePath = abspath(joinpath(datasetFolder, imageName * ".tif"))
    println("Cargando imagen desde: ", imagePath)
    
    # Verificar existencia del archivo
    !isfile(imagePath) && return nothing

    # Cargar y convertir imagen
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


function loadImagesNCHW(datasetFolder::String;
    datasetType::DataType=Float32, resolution::Int=128)
    #
    # Codigo a desarrollar
    #
end;


showImage(image      ::AbstractArray{<:Real,2}                                      ) = display(Gray.(image));
showImage(imagesNCHW ::AbstractArray{<:Real,4}                                      ) = display(Gray.(     hcat([imagesNCHW[ i,1,:,:] for i in 1:size(imagesNCHW ,1)]...)));
showImage(imagesNCHW1::AbstractArray{<:Real,4}, imagesNCHW2::AbstractArray{<:Real,4}) = display(Gray.(vcat(hcat([imagesNCHW1[i,1,:,:] for i in 1:size(imagesNCHW1,1)]...), hcat([imagesNCHW2[i,1,:,:] for i in 1:size(imagesNCHW2,1)]...))));



function loadMNISTDataset(datasetFolder::String; labels::AbstractArray{Int,1}=0:9, datasetType::DataType=Float32)
    #
    # Codigo a desarrollar
    #
end;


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
    #
    # Codigo a desarrollar
    #
end;



function loadStreamLearningDataset(datasetFolder::String; datasetType::DataType=Float32)
    #
    # Codigo a desarrollar
    #
end;


# ----------------------------------------------------------------------------------------------
# ------------------------------------- Ejercicio 2 --------------------------------------------
# ----------------------------------------------------------------------------------------------

using Flux

indexOutputLayer(ann::Chain) = length(ann) - (ann[end]==softmax);

function newClassCascadeNetwork(numInputs::Int, numOutputs::Int)
    #
    # Codigo a desarrollar
    #
end;

function addClassCascadeNeuron(previousANN::Chain; transferFunction::Function=σ)
    #
    # Codigo a desarrollar
    #
end;

function trainClassANN!(ann::Chain, trainingDataset::Tuple{AbstractArray{<:Real,2}, AbstractArray{Bool,2}}, trainOnly2LastLayers::Bool;
    maxEpochs::Int=1000, minLoss::Real=0.0, learningRate::Real=0.001, minLossChange::Real=1e-7, lossChangeWindowSize::Int=5)
    #
    # Codigo a desarrollar
    #
end;


function trainClassCascadeANN(maxNumNeurons::Int,
    trainingDataset::Tuple{AbstractArray{<:Real,2}, AbstractArray{Bool,2}};
    transferFunction::Function=σ,
    maxEpochs::Int=1000, minLoss::Real=0.0, learningRate::Real=0.001, minLossChange::Real=1e-7, lossChangeWindowSize::Int=5)
    #
    # Codigo a desarrollar
    #
end;

function trainClassCascadeANN(maxNumNeurons::Int,
    trainingDataset::  Tuple{AbstractArray{<:Real,2}, AbstractArray{Bool,1}};
    transferFunction::Function=σ,
    maxEpochs::Int=100, minLoss::Real=0.0, learningRate::Real=0.01, minLossChange::Real=1e-7, lossChangeWindowSize::Int=5)
    #
    # Codigo a desarrollar
    #
end;