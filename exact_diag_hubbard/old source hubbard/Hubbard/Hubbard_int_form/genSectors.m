function [states, totalMomentum,meshCoords] = genSectors(numElec,Nx, Ny)
    
    % permutations without replacement: no two electron on the same K space point,and distinguish electrons
    % where the points are indexed from 1 to (Nx * Ny)
    gridCombi = sortrows(combinator(Nx * Ny, numElec, 'c')); 
    
    %Get a set of coords in K space
    [xx, yy] = meshgrid(0:(Nx-1),0:(Ny-1));
    meshCoords = [xx(:), yy(:)];

    % This is the only bit of code that is hardcoded to the number of electrons. Will write a loop later to generalise
    % kx, ky for each electron in order kx1,ky1,kx2,ky2,etc
    if numElec == 2         
        states = [meshCoords(gridCombi(:,1),:) meshCoords(gridCombi(:,2),:)]; %two electrons
    elseif numElec == 4
        states = [meshCoords(gridCombi(:,1),:) meshCoords(gridCombi(:,2),:)  meshCoords(gridCombi(:,3),:)  meshCoords(gridCombi(:,4),:)];%four electrons
    elseif numElec == 6
        states = [meshCoords(gridCombi(:,1),:) meshCoords(gridCombi(:,2),:)  meshCoords(gridCombi(:,3),:)  meshCoords(gridCombi(:,4),:)  meshCoords(gridCombi(:,5),:) meshCoords(gridCombi(:,6),:)];
    else
        error('Not configured for %d electrons\n',numElec);
    end

    % Find the total momentum in Kx and Ky 
    kxInd = 1:2:(numElec *2);
    kyInd = 2:2:(numElec *2);
    totalMomentum = [mod(sum(states(:, kxInd),2),Nx) mod(sum(states(:, kyInd),2),Ny)];

   
end

