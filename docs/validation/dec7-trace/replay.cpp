#include "model.h"
#include <mpi.h>
#include <stdexcept>
#include <string>
int main(int argc,char** argv) {
    MPI_Init(&argc,&argv);
    int rank; MPI_Comm_rank(MPI_COMM_WORLD,&rank);
    if(argc!=2)throw std::runtime_error("supply replay directory");
    {
        PhiTinyMoEModel model("/mc/project-data/model.bin");
        model.replay(std::string(argv[1]) + "/" + std::to_string(rank) + ".plan");
    }
    MPI_Finalize();
}
