#include "XSbench_header.cuh"
#include <papi.h>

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
	
	// PAPI variables
	long long cycles_start, cycles_end;
	int retval;
	int eventSet = PAPI_NULL;
    long long values[2];
    int ret;

    // Create and start event set
    if ((ret = PAPI_library_init(PAPI_VER_CURRENT)) != PAPI_VER_CURRENT) {
        fprintf(stderr, "PAPI init error: %s\n", PAPI_strerror(ret));
        return;
    }
    if ((ret = PAPI_create_eventset(&eventSet)) != PAPI_OK) {
        fprintf(stderr, "PAPI create event set error: %s\n", PAPI_strerror(ret));
        return;
    }
    if ((ret = PAPI_add_named_event(eventSet, "nvml:::Quadro_RTX_6000:device_0:power")) != PAPI_OK) {
        fprintf(stderr, "Error adding power event: %s\n", PAPI_strerror(ret));
        return;
    }
    if ((ret = PAPI_add_named_event(eventSet, "nvml:::Quadro_RTX_6000:device_0:temperature")) != PAPI_OK) {
        fprintf(stderr, "Error adding temperature event: %s\n", PAPI_strerror(ret));
        return;
    }

    if ((ret = PAPI_start(eventSet)) != PAPI_OK) {
        fprintf(stderr, "PAPI start error: %s\n", PAPI_strerror(ret));
        return;
    }

	// Process CLI Fields -- store in "Inputs" structure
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

	// Start Simulation Timer and PAPI cycle counter
	omp_start = get_time();
	cycles_start = PAPI_get_real_cyc();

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

	// End Simulation Timer and PAPI cycle counter
	omp_end = get_time();
	cycles_end = PAPI_get_real_cyc();

	if ((ret = PAPI_stop(eventSet, values)) != PAPI_OK) {
        fprintf(stderr, "PAPI stop error: %s\n", PAPI_strerror(ret));
        return;
    }

	printf("GPU Power (mW): %lld\n", values[0]);
    printf("GPU Temperature (C): %lld\n", values[1]);

	if( mype == 0)	
	{	
		printf("\n" );
		printf("Simulation complete.\n" );
		printf("Total CPU cycles: %lld\n", cycles_end - cycles_start);
	}

	// Release device memory
	release_device_memory(GSD);

	// Final Hash Step
	verification = verification % 999983;

	// Print / Save Results and Exit
	int is_invalid_result = print_results( in, mype, omp_end-omp_start, nprocs, verification );

	return is_invalid_result;
}
