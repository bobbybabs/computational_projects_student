    gridCombi = sortrows(combinator(Nx * Ny, numElec, 'p')); 
    %Get a set of coords in K space
    [xx, yy] = meshgrid(0:(Nx-1),0:(Ny-1));
    meshCoords = [xx(:), yy(:)];
    % kx, kx for each electron in order kx1,ky1,kx2,ky2,etc
    if numElec == 2         
        states = [meshCoords(gridCombi(:,1),:) meshCoords(gridCombi(:,2),:)]; % ****hardcoded for two electrons
    elseif numElec == 4
        states = [meshCoords(gridCombi(:,1),:) meshCoords(gridCombi(:,2),:) ...
            meshCoords(gridCombi(:,3),:)  meshCoords(gridCombi(:,4),:)];% ****hardcoded for four electrons
    else
        error('Not configured for %d electrons\n',numElec);
    end
    % Find the total momentum in Kx and Ky for a given filling
    kxInd = 1:2:(numElec *2);
    kyInd = 2:2:(numElec *2);
    totalMomentum = [mod(sum(states(:, kxInd),2),Nx) mod(sum(states(:, kyInd),2),Ny)];