#include "XSbench_header.cuh"
#include <papi.h>
#include <stdio.h>

int main( int argc, char* argv[] )
{
	// =====================================================================
	// Initialization & Command Line Read-In
	// =====================================================================
	int version = 20;
	int mype = 0;
	double omp_start, omp_end;
	int nprocs = 1;
	unsigned long long verification;

	// PAPI initialization
	int retval = PAPI_library_init(PAPI_VER_CURRENT);
	if (retval != PAPI_VER_CURRENT) {
		printf("PAPI library init error!\n");
		return 1;
	}

	int EventSet = PAPI_NULL;
	long long values[1];
	PAPI_create_eventset(&EventSet);

    // Try CUDA-specific native events that don't require perf counters
    retval = PAPI_add_named_event(EventSet, "cuda:::sm__inst_executed_pipe_fp32");
    if (retval != PAPI_OK) {
        printf("Error adding CUDA FP32 event! Trying FP64...\n");
        retval = PAPI_add_named_event(EventSet, "cuda:::sm__inst_executed_pipe_fp64");
        if (retval != PAPI_OK) {
            printf("Error adding CUDA FP64 event! Trying FP16...\n");
            retval = PAPI_add_named_event(EventSet, "cuda:::sm__inst_executed_pipe_fp16");
            if (retval != PAPI_OK) {
                printf("Error adding any CUDA FP event! Trying basic CUDA event...\n");
                // Try a basic CUDA memory event
                retval = PAPI_add_named_event(EventSet, "cuda:::dram__bytes");
                if (retval != PAPI_OK) {
                    printf("Error adding any CUDA event! CUDA component may not be working.\n");
                    printf("Performance monitoring may be restricted in this container.\n");
                    printf("Try running container with --privileged flag.\n");
                    return 1;
                }
                printf("Using CUDA DRAM bytes transferred\n");
            } else {
                printf("Using CUDA FP16 instructions executed\n");
            }
        } else {
            printf("Using CUDA FP64 instructions executed\n");
        }
    } else {
        printf("Using CUDA FP32 instructions executed\n");
    }	// Process CLI Fields -- store in "Inputs" structure
	Inputs in = read_CLI( argc, argv );

	// Print-out of Input Summary
	if( mype == 0 )
		print_inputs( in, nprocs, version );

	// =====================================================================
	// Prepare Nuclide Energy Grids, Unionized Energy Grid, & Material Data
	// This is not reflective of a real Monte Carlo simulation workload,
	// therefore, do not profile this region!
	// =====================================================================
	
	SimulationData SD;

	// If read from file mode is selected, skip initialization and load
	// all simulation data structures from file instead
	if( in.binary_mode == READ )
		SD = binary_read(in);
	else
		SD = grid_init_do_not_profile( in, mype );

	// If writing from file mode is selected, write all simulation data
	// structures to file
	if( in.binary_mode == WRITE && mype == 0 )
		binary_write(in, SD);

	// Move data to GPU
	SimulationData GSD = move_simulation_data_to_device( in, mype, SD );

	// =====================================================================
	// Cross Section (XS) Parallel Lookup Simulation
	// This is the section that should be profiled, as it reflects a 
	// realistic continuous energy Monte Carlo macroscopic cross section
	// lookup kernel.
	// =====================================================================
	if( mype == 0 )
	{
		printf("\n");
		border_print();
		center_print("SIMULATION", 79);
		border_print();
	}

	// Start Simulation Timer
	omp_start = get_time();

		// Start counting FLOPs
		PAPI_start(EventSet);

	// Run simulation
	if( in.simulation_method == EVENT_BASED )
	{
		if( in.kernel_id == 0 )
			verification = run_event_based_simulation_baseline(in, GSD, mype);
		else if( in.kernel_id == 1 )
			verification = run_event_based_simulation_optimization_1(in, GSD, mype);
		else if( in.kernel_id == 2 )
			verification = run_event_based_simulation_optimization_2(in, GSD, mype);
		else if( in.kernel_id == 3 )
			verification = run_event_based_simulation_optimization_3(in, GSD, mype);
		else if( in.kernel_id == 4 )
			verification = run_event_based_simulation_optimization_4(in, GSD, mype);
		else if( in.kernel_id == 5 )
			verification = run_event_based_simulation_optimization_5(in, GSD, mype);
		else if( in.kernel_id == 6 )
			verification = run_event_based_simulation_optimization_6(in, GSD, mype);
		else
		{
			printf("Error: No kernel ID %d found!\n", in.kernel_id);
			exit(1);
		}
	}
	else
	{
		printf("History-based simulation not implemented in CUDA code. Instead,\nuse the event-based method with \"-m event\" argument.\n");
		exit(1);
	}

	if( mype == 0)	
	{	
		printf("\n" );
		printf("Simulation complete.\n" );
	}

	// End Simulation Timer
	omp_end = get_time();

    // Stop counting and print result
    PAPI_stop(EventSet, values);
    printf("CUDA performance counter value: %lld\n", values[0]);	// Release device memory
	release_device_memory(GSD);

	// Final Hash Step
	verification = verification % 999983;

	// Print / Save Results and Exit
	int is_invalid_result = print_results( in, mype, omp_end-omp_start, nprocs, verification );

	return is_invalid_result;
}

	/*
	To list available CUDA events inside your container, run:
		papi_component_avail
		papi_event_chooser CUDA
	This will show all supported CUDA events for your system and PAPI build.
	*/
