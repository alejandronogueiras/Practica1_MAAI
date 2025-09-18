
# ----------------------------------------------------------------------------------------------
# ------------------------------------- Ejercicio 1 --------------------------------------------
# ----------------------------------------------------------------------------------------------

import FileIO.load
using DelimitedFiles
using JLD2
using Images

function fileNamesFolder(folderName::String, extension::String)
    #
    # Codigo a desarrollar
    #
end;



function loadDataset(datasetName::String, datasetFolder::String;
    datasetType::DataType=Float32)
    #
    # Codigo a desarrollar
    #
end;



function loadImage(imageName::String, datasetFolder::String;
    datasetType::DataType=Float32, resolution::Int=128)
    #
    # Codigo a desarrollar
    #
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
    names = fileNamesFolder(datasetFolder, "tif");
    images =loadImage.(names, Ref(datasetFolder); datasetType=datasetType, resolution=resolution);
    x = convertImagesNCHW(images);
    return Array{datasetType}(x);
    
end;


showImage(image      ::AbstractArray{<:Real,2}                                      ) = display(Gray.(image));
showImage(imagesNCHW ::AbstractArray{<:Real,4}                                      ) = display(Gray.(     hcat([imagesNCHW[ i,1,:,:] for i in 1:size(imagesNCHW ,1)]...)));
showImage(imagesNCHW1::AbstractArray{<:Real,4}, imagesNCHW2::AbstractArray{<:Real,4}) = display(Gray.(vcat(hcat([imagesNCHW1[i,1,:,:] for i in 1:size(imagesNCHW1,1)]...), hcat([imagesNCHW2[i,1,:,:] for i in 1:size(imagesNCHW2,1)]...))));



function loadMNISTDataset(datasetFolder::String; labels::AbstractArray{Int,1}=0:9,
                          datasetType::DataType=Float32)
    data = load(joinpath(datasetFolder, "MNIST.jld2"))
    train_imgs, train_labels = data["train_imgs"], data["train_labels"]
    test_imgs,  test_labels  = data["test_imgs"],  data["test_labels"]

    if -1 in labels
        keep = setdiff(labels, [-1])
        train_labels[.!in.(train_labels, Ref(keep))] .= -1
        test_labels[.!in.(test_labels,  Ref(keep))]  .= -1
    else
        train_mask = in.(train_labels, Ref(labels))
        test_mask  = in.(test_labels,  Ref(labels))
        train_imgs   = train_imgs[train_mask]
        train_labels = train_labels[train_mask]
        test_imgs    = test_imgs[test_mask]
        test_labels  = test_labels[test_mask]
    end

    train_X = convertImagesNCHW(train_imgs)
    test_X  = convertImagesNCHW(test_imgs)

    train_X = Array{datasetType}(train_X)
    test_X  = Array{datasetType}(test_X)

    return (train_X, train_labels, test_X, test_labels)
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
    #
    # Codigo a desarrollar
    #
end;



function loadStreamLearningDataset(datasetFolder::String; datasetType::DataType=Float32)
    #
    # Codigo a desarrollar
    #
end;