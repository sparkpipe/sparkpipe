#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "sparkpipe/spark_device.h"
#include "sparkpipe/spark_f8c12_codec.h"
#include "inference/runner/device_ops.h"
#include "inference/runner/device_indexer.h"

#define UNIT_BF16 (1.0 / 256.0)
#define UNIT_F32 (1.0 / 16777216.0)
#define FUNCTION_ERROR (16.0 * UNIT_F32)

static int failures;
static SparkDeviceOps ops;
static SparkDeviceQueue *queue;
static FILE *receipt;
static uint64_t rng_state = 0x9e3779b97f4a7c15ull;

static uint64_t NextRandom(void)
{
	rng_state ^= rng_state << 13;
	rng_state ^= rng_state >> 7;
	rng_state ^= rng_state << 17;
	return(rng_state);
}

static double Uniform(void)
{
	return((double)(NextRandom() >> 11) / 9007199254740992.0);
}

static double Normal(void)
{
	double u = Uniform(), v = Uniform();
	if ( u < 1e-300 )
		u = 1e-300;
	return(sqrt(-2.0 * log(u)) * cos(6.283185307179586 * v));
}

static float Bf16(uint16_t bits)
{
	uint32_t word = (uint32_t)bits << 16;
	float value;
	memcpy(&value,&word,4);
	return(value);
}

static uint16_t ToBf16(float value)
{
	uint32_t bits;
	memcpy(&bits,&value,4);
	if ( (bits & 0x7fffffffu) > 0x7f800000u )
		return((uint16_t)((bits >> 16) | 0x40u));
	return((uint16_t)((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16));
}

static double RoundBf16(double value)
{
	return(Bf16(ToBf16((float)value)));
}

static double Gamma(double terms)
{
	return(terms * UNIT_F32 / (1.0 - terms * UNIT_F32));
}

static double FlipSlack(double exact, double relative)
{
	const double rounded = RoundBf16(exact), low = RoundBf16(exact * (1.0 - relative)), high = RoundBf16(exact * (1.0 + relative));
	return(fmax(fabs(low - rounded),fabs(high - rounded)));
}

static double Silu(double x)
{
	return(x / (1.0 + exp(-x)));
}

static double Sigmoid(double x)
{
	return(1.0 / (1.0 + exp(-x)));
}

static void *Shared(SparkDeviceBuffer *buffer, uint64_t bytes, const char *owner)
{
	if ( SparkDeviceAllocate(buffer,SPARK_DEVICE_SPACE_SHARED_COHERENT,bytes,owner) != SPARK_STATUS_OK )
	{
		printf("FAIL allocate %s (%llu bytes): %s\n",owner,(unsigned long long)bytes,SparkDeviceLastError()->text);
		exit(1);
	}
	return(buffer->host);
}

static SparkTensor Whole(const SparkDeviceBuffer *buffer)
{
	return(SparkTensorAt(buffer,0u,buffer->bytes));
}

static void FillBf16(uint16_t *values, uint64_t count, double scale)
{
	uint64_t index;
	for ( index = 0u; index < count; index++ )
		values[index] = ToBf16((float)(Normal() * scale));
}

static int Run(SparkStatus status, const char *what)
{
	if ( status != SPARK_STATUS_OK )
	{
		printf("FAIL %s: status %d\n",what,(int)status);
		failures++;
		return(0);
	}
	status = SparkDeviceQueueWait(queue,SPARK_DEVICE_WAIT_FOREVER);
	if ( status != SPARK_STATUS_OK )
	{
		printf("FAIL %s: wait %d %s\n",what,(int)status,SparkDeviceLastError()->text);
		failures++;
		return(0);
	}
	return(1);
}

typedef struct Check
{
	double worst;
	double worst_error;
	double worst_tolerance;
	uint64_t count;
	uint64_t bad;
} Check;

static void Observe(Check *check, double got, double expected, double tolerance)
{
	const double error = fabs(got - expected);
	const double ratio = tolerance > 0.0 ? error / tolerance : (error > 0.0 ? INFINITY : 0.0);
	if ( !(ratio <= 1.0) )
		check->bad++;
	if ( ratio > check->worst || isnan(ratio) )
	{
		check->worst = isnan(ratio) ? INFINITY : ratio;
		check->worst_error = error;
		check->worst_tolerance = tolerance;
	}
	check->count++;
}

static const char *JsonNumber(double value, char *text, size_t bytes)
{
	if ( isfinite(value) )
		snprintf(text,bytes,"%.6g",value);
	else
		snprintf(text,bytes,"null");
	return(text);
}

static void Report(const char *op, const char *shape, const Check *clean, const Check *corrupted, const char *tolerance)
{
	char ratio[32], control_ratio[32];
	const int clean_pass = clean->bad == 0u && clean->count != 0u;
	const int control_fails = corrupted->bad != 0u;
	printf("%s %-22s %-44s checked %9llu worst error/tolerance %.3f; corrupted input: %llu outside tolerance (%s)\n",
		clean_pass && control_fails ? "PASS" : "FAIL",op,shape,(unsigned long long)clean->count,clean->worst,
		(unsigned long long)corrupted->bad,control_fails ? "control fails as required" : "CONTROL DID NOT FAIL");
	if ( !clean_pass || !control_fails )
		failures++;
	if ( receipt != 0 )
		fprintf(receipt,"%s{\"op\":\"%s\",\"shape\":\"%s\",\"checked\":%llu,\"worst_ratio\":%s,\"worst_error\":%.6g,\"worst_tolerance\":%.6g,"
			"\"outside\":%llu,\"control_outside\":%llu,\"control_worst_ratio\":%s,\"tolerance\":\"%s\",\"pass\":%s}",
			ftell(receipt) > 2 ? ",\n" : "",op,shape,(unsigned long long)clean->count,JsonNumber(clean->worst,ratio,sizeof(ratio)),clean->worst_error,
			clean->worst_tolerance,(unsigned long long)clean->bad,(unsigned long long)corrupted->bad,
			JsonNumber(corrupted->worst,control_ratio,sizeof(control_ratio)),tolerance,clean_pass && control_fails ? "true" : "false");
}

static void TestGather(void)
{
	enum { TABLE = 4096, WIDTH = 5120, ROWS = 7 };
	SparkDeviceBuffer table, ids, out;
	uint16_t *t = (uint16_t *)Shared(&table,(uint64_t)TABLE * WIDTH * 2u,"gather table");
	uint32_t *id = (uint32_t *)Shared(&ids,ROWS * 4u,"gather ids");
	uint16_t *o = (uint16_t *)Shared(&out,(uint64_t)ROWS * WIDTH * 2u,"gather out");
	Check clean, corrupted;
	uint32_t pass, row, i, error;
	FillBf16(t,(uint64_t)TABLE * WIDTH,1.0);
	for ( row = 0u; row < ROWS; row++ )
		id[row] = row == 0u ? TABLE - 1u : (uint32_t)(NextRandom() % TABLE);
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted;
		uint16_t saved = t[(uint64_t)id[3] * WIDTH + 77u];
		memset(check,0,sizeof(*check));
		if ( pass == 1u )
			t[(uint64_t)id[3] * WIDTH + 77u] = ToBf16(Bf16(saved) + 1.0f);
		if ( !Run(SparkOpsGather(&ops,queue,Whole(&table),Whole(&ids),Whole(&out),ROWS,WIDTH,TABLE),"gather") )
			return;
		if ( pass == 1u )
			t[(uint64_t)id[3] * WIDTH + 77u] = saved;
		for ( row = 0u; row < ROWS; row++ )
			for ( i = 0u; i < WIDTH; i++ )
				Observe(check,Bf16(o[(uint64_t)row * WIDTH + i]),Bf16(t[(uint64_t)id[row] * WIDTH + i]),0.0);
	}
	SparkDeviceOpsTakeError(&ops,&error);
	Report("gather_rows","rows 7, width 5120, table 4096",&clean,&corrupted,"exact: a gather copies bytes");
	id[0] = TABLE;
	Run(SparkOpsGather(&ops,queue,Whole(&table),Whole(&ids),Whole(&out),ROWS,WIDTH,TABLE),"gather out of range");
	if ( SparkDeviceOpsTakeError(&ops,&error) != SPARK_STATUS_IO_ERROR || error != 1u )
	{
		printf("FAIL gather_rows: an id outside the table did not raise the device error word\n");
		failures++;
	}
	else
		printf("PASS gather_rows            an id outside the table raises the device error word for row %u\n",error - 1u);
	SparkDeviceFree(&table);
	SparkDeviceFree(&ids);
	SparkDeviceFree(&out);
}

static void TestRmsNormResidual(uint32_t rows, uint32_t round_first)
{
	enum { DIM = 5120 };
	SparkDeviceBuffer hidden, addend, weight, out;
	uint16_t *h = (uint16_t *)Shared(&hidden,(uint64_t)rows * DIM * 2u,"norm hidden");
	uint16_t *a = (uint16_t *)Shared(&addend,(uint64_t)rows * DIM * 2u,"norm addend");
	float *w = (float *)Shared(&weight,DIM * 4u,"norm weight");
	uint16_t *o = (uint16_t *)Shared(&out,(uint64_t)rows * DIM * 2u,"norm out");
	uint16_t *original = (uint16_t *)malloc((size_t)rows * DIM * 2u);
	SparkNormParams params;
	SparkTensor addend_tensor = Whole(&addend);
	Check clean, corrupted, sums;
	char shape[64];
	uint32_t pass, row, i;
	FillBf16(h,(uint64_t)rows * DIM,2.0);
	FillBf16(a,(uint64_t)rows * DIM,1.0);
	for ( i = 0u; i < DIM; i++ )
		w[i] = round_first != 0u ? Bf16(ToBf16((float)(1.0 + 0.3 * Normal()))) : (float)(1.0 + 0.3 * Normal());
	memcpy(original,h,(size_t)rows * DIM * 2u);
	memset(&params,0,sizeof(params));
	params.rows = rows;
	params.dimension = DIM;
	params.input_stride = params.output_stride = DIM;
	params.has_addend = 1u;
	params.write_sum = 1u;
	params.epsilon = 1e-6f;
	params.round_first = round_first;
	memset(&sums,0,sizeof(sums));
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted;
		memset(check,0,sizeof(*check));
		memcpy(h,original,(size_t)rows * DIM * 2u);
		if ( pass == 1u )
			h[(uint64_t)(rows - 1u) * DIM + 5u] = ToBf16(Bf16(original[(uint64_t)(rows - 1u) * DIM + 5u]) * -4.0f);
		if ( !Run(SparkOpsRmsNormResidual(&ops,queue,Whole(&hidden),&addend_tensor,Whole(&weight),Whole(&out),&params),"rmsnorm_residual") )
			break;
		for ( row = 0u; row < rows; row++ )
		{
			double square = 0.0, x[DIM];
			for ( i = 0u; i < DIM; i++ )
			{
				const uint64_t at = (uint64_t)row * DIM + i;
				x[i] = Bf16(ToBf16(Bf16(original[at]) + Bf16(a[at])));
				square += x[i] * x[i];
				if ( pass == 0u )
					Observe(&sums,Bf16(h[at]),x[i],0.0);
			}
			const double scale = 1.0 / sqrt(square / DIM + 1e-6);
			const double scale_error = Gamma(DIM) + FUNCTION_ERROR;
			for ( i = 0u; i < DIM; i++ )
			{
				if ( round_first != 0u )
				{
					const double inner = RoundBf16(x[i] * scale), inner_slack = FlipSlack(x[i] * scale,scale_error + 4.0 * UNIT_F32);
					const double y = RoundBf16(inner * w[i]);
					Observe(check,Bf16(o[(uint64_t)row * DIM + i]),y,inner_slack != 0.0 ? fabs(w[i]) * inner_slack + 2.0 * UNIT_BF16 * fabs(y) : 0.0);
				}
				else
				{
					const double y = x[i] * scale * w[i];
					Observe(check,Bf16(o[(uint64_t)row * DIM + i]),y,UNIT_BF16 * fabs(y) + (1.0 + UNIT_BF16) * (scale_error + 4.0 * UNIT_F32) * fabs(y));
				}
			}
		}
	}
	snprintf(shape,sizeof(shape),"rows %u, dim 5120, residual written%s",rows,round_first != 0u ? ", rounded before the gain" : "");
	Report("rmsnorm_residual",shape,&clean,&corrupted,round_first != 0u ?
		"bf16(bf16(x r) w) exactly, except where x r lies within (gamma_5120 + 16 eps32 + 4 eps32)|x r| of a bf16 midpoint" :
		"u|y| + (1+u)(gamma_5120 + 16 eps32 + 4 eps32)|y| on the rounded sum, u = 2^-8, eps32 = 2^-24");
	if ( sums.bad != 0u )
	{
		printf("FAIL rmsnorm_residual: the written residual is not bf16(hidden + addend) at %llu elements\n",(unsigned long long)sums.bad);
		failures++;
	}
	free(original);
	SparkDeviceFree(&hidden);
	SparkDeviceFree(&addend);
	SparkDeviceFree(&weight);
	SparkDeviceFree(&out);
}

static void TestRmsNormWeightless(uint32_t rows)
{
	enum { DIM = 6656 };
	SparkDeviceBuffer hidden;
	uint16_t *h = (uint16_t *)Shared(&hidden,(uint64_t)rows * DIM * 2u,"weightless norm hidden");
	uint16_t *original = (uint16_t *)malloc((size_t)rows * DIM * 2u);
	SparkNormParams params;
	Check clean, corrupted;
	char shape[64];
	uint32_t pass, row, i;
	FillBf16(h,(uint64_t)rows * DIM,3.0);
	memcpy(original,h,(size_t)rows * DIM * 2u);
	memset(&params,0,sizeof(params));
	params.rows = rows;
	params.dimension = DIM;
	params.input_stride = params.output_stride = DIM;
	params.epsilon = 1e-5f;
	params.weightless = 1u;
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted;
		memset(check,0,sizeof(*check));
		memcpy(h,original,(size_t)rows * DIM * 2u);
		if ( pass == 1u )
			h[(uint64_t)(rows - 1u) * DIM + 9u] = ToBf16(Bf16(original[(uint64_t)(rows - 1u) * DIM + 9u]) * -4.0f);
		if ( !Run(SparkOpsRmsNormResidual(&ops,queue,Whole(&hidden),0,Whole(&hidden),Whole(&hidden),&params),"rmsnorm_residual weightless") )
			break;
		for ( row = 0u; row < rows; row++ )
		{
			double square = 0.0;
			for ( i = 0u; i < DIM; i++ )
				square += (double)Bf16(original[(uint64_t)row * DIM + i]) * Bf16(original[(uint64_t)row * DIM + i]);
			const double scale = 1.0 / sqrt(square / DIM + 1e-5);
			const double scale_error = Gamma(DIM) + FUNCTION_ERROR;
			for ( i = 0u; i < DIM; i++ )
			{
				const double y = Bf16(original[(uint64_t)row * DIM + i]) * scale;
				Observe(check,Bf16(h[(uint64_t)row * DIM + i]),y,UNIT_BF16 * fabs(y) + (1.0 + UNIT_BF16) * (scale_error + 2.0 * UNIT_F32) * fabs(y));
			}
		}
	}
	snprintf(shape,sizeof(shape),"rows %u, dim 6656, in place, no weight",rows);
	Report("rmsnorm_weightless",shape,&clean,&corrupted,"u|y| + (1+u)(gamma_6656 + 16 eps32 + 2 eps32)|y|, u = 2^-8, eps32 = 2^-24");
	free(original);
	SparkDeviceFree(&hidden);
}

static void TestRmsNormGate(uint32_t rows, uint32_t sigmoid_gate, uint32_t weight_f32, uint32_t round_once)
{
	enum { HEADS = 48, HEAD = 128, STRIDE = 6144, GATE_STRIDE = 16384, GATE_OFFSET = 10240 };
	SparkDeviceBuffer input, gate, weight, out;
	uint16_t *x = (uint16_t *)Shared(&input,(uint64_t)rows * STRIDE * 2u,"gate norm input");
	uint16_t *g = (uint16_t *)Shared(&gate,(uint64_t)rows * GATE_STRIDE * 2u,"gate norm gate");
	void *w_bytes = Shared(&weight,HEAD * (weight_f32 != 0u ? 4u : 2u),"gate norm weight");
	uint16_t *w = (uint16_t *)w_bytes;
	float *wf = (float *)w_bytes;
	uint16_t *o = (uint16_t *)Shared(&out,(uint64_t)rows * STRIDE * 2u,"gate norm out");
	SparkGatedNormParams params;
	Check clean, corrupted;
	char shape[96];
	uint32_t pass, row, head, i;
	FillBf16(x,(uint64_t)rows * STRIDE,0.5);
	FillBf16(g,(uint64_t)rows * GATE_STRIDE,1.5);
	for ( i = 0u; i < HEAD; i++ )
		if ( weight_f32 != 0u )
			wf[i] = (float)(1.0 + 0.2 * Normal());
		else
			w[i] = ToBf16((float)(1.0 + 0.2 * Normal()));
	memset(&params,0,sizeof(params));
	params.rows = rows;
	params.heads = HEADS;
	params.head_dimension = HEAD;
	params.input_stride = params.output_stride = STRIDE;
	params.gate_stride = GATE_STRIDE;
	params.gate_offset = GATE_OFFSET;
	params.epsilon = 1e-6f;
	params.sigmoid_gate = sigmoid_gate;
	params.weight_f32 = weight_f32 != 0u ? 1u : 0u;
	params.round_norm = weight_f32 == 2u ? 1u : 0u;
	params.round_once = round_once;
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted;
		const uint64_t poke = (uint64_t)(rows / 2u) * STRIDE + 7u * HEAD + 3u;
		const uint16_t saved = x[poke];
		memset(check,0,sizeof(*check));
		if ( pass == 1u )
			x[poke] = ToBf16(Bf16(saved) * 3.0f + 0.5f);
		if ( !Run(SparkOpsRmsNormGate(&ops,queue,Whole(&input),Whole(&gate),Whole(&weight),Whole(&out),&params),"rmsnorm_gate") )
			break;
		x[poke] = saved;
		for ( row = 0u; row < rows; row++ )
			for ( head = 0u; head < HEADS; head++ )
			{
				const uint16_t *v = x + (uint64_t)row * STRIDE + head * HEAD;
				double square = 0.0;
				for ( i = 0u; i < HEAD; i++ )
					square += (double)Bf16(v[i]) * Bf16(v[i]);
				const double scale = 1.0 / sqrt(square / HEAD + 1e-6);
				for ( i = 0u; i < HEAD; i++ )
				{
					const double z = Bf16(g[(uint64_t)row * GATE_STRIDE + GATE_OFFSET + head * HEAD + i]);
					const double activation = sigmoid_gate != 0u ? Sigmoid(z) : Silu(z);
					if ( weight_f32 == 2u )
					{
						const double exact = Bf16(v[i]) * scale * wf[i], y = RoundBf16(exact) * activation;
						const double slack = FlipSlack(exact,Gamma(HEAD) + FUNCTION_ERROR + 3.0 * UNIT_F32);
						Observe(check,Bf16(o[(uint64_t)row * STRIDE + head * HEAD + i]),y,
							UNIT_BF16 * fabs(y) + fabs(activation) * slack * (1.0 + UNIT_BF16) + (2.0 * FUNCTION_ERROR + 2.0 * UNIT_F32) * fabs(y) + 1e-30);
						continue;
					}
					if ( round_once != 0u )
					{
						const double y = Bf16(v[i]) * scale * Bf16(w[i]) * activation;
						const double tolerance = UNIT_BF16 * fabs(y) + (Gamma(HEAD) + 3.0 * FUNCTION_ERROR + 4.0 * UNIT_F32) * fabs(y);
						Observe(check,Bf16(o[(uint64_t)row * STRIDE + head * HEAD + i]),y,tolerance);
						continue;
					}
					if ( weight_f32 != 0u )
					{
						const double y = Bf16(v[i]) * scale * wf[i] * activation;
						const double tolerance = UNIT_BF16 * fabs(y) + (Gamma(HEAD) + 3.0 * FUNCTION_ERROR + 4.0 * UNIT_F32) * fabs(y);
						Observe(check,Bf16(o[(uint64_t)row * STRIDE + head * HEAD + i]),y,tolerance);
						continue;
					}
					const double exact = Bf16(v[i]) * scale, normed = RoundBf16(exact);
					const double first = FlipSlack(exact,Gamma(HEAD) + FUNCTION_ERROR + 2.0 * UNIT_F32);
					const double weighted = RoundBf16(normed * Bf16(w[i]));
					const double second = first != 0.0 ? fabs((double)Bf16(w[i])) * first + 2.0 * UNIT_BF16 * (fabs(weighted) + fabs((double)Bf16(w[i])) * first) : 0.0;
					const double y = weighted * activation;
					const double tolerance = UNIT_BF16 * fabs(y) + fabs(activation) * second + (2.0 * FUNCTION_ERROR + 2.0 * UNIT_F32) * fabs(y);
					Observe(check,Bf16(o[(uint64_t)row * STRIDE + head * HEAD + i]),y,tolerance);
				}
			}
	}
	snprintf(shape,sizeof(shape),"rows %u, 48 heads x 128, %s gate in fused row%s",rows,sigmoid_gate != 0u ? "sigmoid" : "silu",
		round_once != 0u ? ", bf16 weight, rounded once" : weight_f32 == 2u ? ", f32 weight, norm rounded" : weight_f32 != 0u ? ", f32 weight" : "");
	Report("rmsnorm_gate",shape,&clean,&corrupted,weight_f32 == 2u ? "bf16(bf16(x r w) act(g)): u|y| + |act| flip slack of the norm rounding + (2*16 + 2) eps32 |y|" :
		weight_f32 != 0u || round_once != 0u ? "one bf16 rounding: u|y| + (gamma_128 + 3*16 + 4) eps32 |y|" :
		"u|y| + |act(z)| (flip slack of both bf16 roundings, propagated) + (2*16 + 2) eps32 |y|");
	SparkDeviceFree(&input);
	SparkDeviceFree(&gate);
	SparkDeviceFree(&weight);
	SparkDeviceFree(&out);
}

typedef struct RopeCase
{
	uint32_t head;
	uint32_t rope;
	uint32_t pairs;
	double theta;
	uint32_t weighted;
	uint32_t rounded;
	double scale;
	double multiply;
	uint32_t interleaved;
	uint32_t output_head_stride;
	uint32_t plain;
	uint32_t round_first;
} RopeCase;

static void TestHeadRopeCase(uint32_t rows, uint32_t heads, uint32_t offset, uint32_t head_stride, const RopeCase *c, const char *label)
{
	const uint32_t HEAD = c->head, ROPE = c->rope, HALF = c->rope / 2u, STRIDE = offset + heads * head_stride;
	const uint32_t OUT = c->output_head_stride != 0u ? c->output_head_stride : HEAD;
	SparkDeviceBuffer input, weight, positions, out;
	uint16_t *x = (uint16_t *)Shared(&input,(uint64_t)rows * STRIDE * sizeof(uint16_t),"rope input");
	float *w = (float *)Shared(&weight,HEAD * sizeof(float),"rope weight");
	uint32_t *pos = (uint32_t *)Shared(&positions,rows * sizeof(uint32_t),"rope positions");
	uint16_t *o = (uint16_t *)Shared(&out,(uint64_t)rows * heads * OUT * sizeof(uint16_t),"rope out");
	double *normed = (double *)malloc(HEAD * sizeof(double)), *slack = (double *)malloc(HEAD * sizeof(double));
	SparkHeadRopeParams params;
	Check clean, corrupted;
	char shape[128];
	uint32_t pass, row, head, i;
	FillBf16(x,(uint64_t)rows * STRIDE,1.0);
	for ( i = 0u; i < HEAD; i++ )
		w[i] = c->round_first != 0u ? Bf16(ToBf16((float)(1.0 + 0.25 * Normal()))) : (float)(1.0 + 0.25 * Normal());
	for ( row = 0u; row < rows; row++ )
		pos[row] = row == 0u ? 262143u : (uint32_t)(NextRandom() % 8192u);
	memset(&params,0,sizeof(params));
	params.rows = rows;
	params.heads = heads;
	params.head_dimension = HEAD;
	params.input_stride = STRIDE;
	params.input_offset = offset;
	params.input_head_stride = head_stride;
	params.output_stride = heads * OUT;
	params.output_head_stride = c->output_head_stride;
	params.interleaved = c->interleaved;
	params.plain = c->plain;
	params.rope_dimension = ROPE;
	params.epsilon = 1e-6f;
	params.has_weight = c->weighted;
	params.round_first = c->round_first;
	params.rope_rounding = c->rounded;
	params.scale = (float)c->scale;
	params.multiply = (float)c->multiply;
	for ( i = 0u; i < c->pairs; i++ )
		params.inverse_frequency[i] = (float)(1.0 / pow(c->theta,(double)(2u * i) / ROPE));
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted;
		const uint64_t poke = (uint64_t)(rows - 1u) * STRIDE + offset + (heads - 1u) * head_stride + 40u;
		const uint16_t saved = x[poke];
		memset(check,0,sizeof(*check));
		if ( pass == 1u )
			x[poke] = ToBf16(Bf16(saved) - 2.0f);
		if ( !Run(SparkOpsHeadRmsNormRope(&ops,queue,Whole(&input),Whole(&weight),Whole(&positions),Whole(&out),&params),"head_rmsnorm_rope") )
			break;
		x[poke] = saved;
		for ( row = 0u; row < rows; row++ )
			for ( head = 0u; head < heads; head++ )
			{
				const uint16_t *v = x + (uint64_t)row * STRIDE + offset + head * head_stride;
				double square = 0.0;
				for ( i = 0u; i < HEAD; i++ )
					square += (double)Bf16(v[i]) * Bf16(v[i]);
				const double scale = c->plain != 0u ? 1.0 : 1.0 / sqrt(square / HEAD + 1e-6);
				for ( i = 0u; i < HEAD; i++ )
				{
					const double gain = c->weighted != 0u ? w[i] : 1.0, multiply = params.multiply;
					const double inner = RoundBf16(Bf16(v[i]) * scale), inner_slack = FlipSlack(Bf16(v[i]) * scale,Gamma(HEAD) + FUNCTION_ERROR + 3.0 * UNIT_F32);
					const uint32_t round_first = c->round_first != 0u && c->weighted != 0u;
					const double first = round_first != 0u ? RoundBf16(inner * gain) : RoundBf16(Bf16(v[i]) * scale * gain);
					const double first_slack = round_first != 0u ? (inner_slack != 0.0 ? fabs(gain) * inner_slack + 2.0 * UNIT_BF16 * fabs(first) : 0.0) :
						FlipSlack(Bf16(v[i]) * scale * gain,Gamma(HEAD) + FUNCTION_ERROR + 3.0 * UNIT_F32);
					normed[i] = multiply != 0.0 ? RoundBf16(first * multiply) : first;
					slack[i] = multiply != 0.0 ? fabs(multiply) * first_slack + FlipSlack(first * multiply,2.0 * UNIT_F32) +
						(first_slack != 0.0 ? UNIT_BF16 * fabs(normed[i]) : 0.0) : first_slack;
				}
				for ( i = 0u; i < HEAD; i++ )
				{
					double y = normed[i], tolerance = slack[i];
					if ( i < ROPE )
					{
						const uint32_t low = c->interleaved != 0u ? i % 2u == 0u : i < HALF, pair = c->interleaved != 0u ? i / 2u : i % HALF;
						const uint32_t other = c->interleaved != 0u ? (low ? i + 1u : i - 1u) : (low ? i + HALF : i - HALF);
						const double angle = (double)(float)((float)pos[row] * params.inverse_frequency[pair]);
						const double partner = low ? -normed[other] : normed[other];
						const double scale = c->scale != 0.0 ? c->scale : 1.0;
						if ( c->rounded == SPARK_ROPE_ROUNDING_TERMS )
						{
							const double cosine = RoundBf16(cos(angle) * scale), sine = RoundBf16(sin(angle) * scale);
							y = RoundBf16(RoundBf16(normed[i] * cosine) + RoundBf16(partner * sine));
							tolerance = UNIT_BF16 * (fabs(y) + fabs(normed[i] * cosine) + fabs(partner * sine) + fabs(normed[i]) + fabs(partner)) +
								slack[i] + slack[other];
						}
						else if ( c->rounded == SPARK_ROPE_ROUNDING_BF16_TRIG )
						{
							const double cosine = RoundBf16(cos(angle) * scale), sine = RoundBf16(sin(angle) * scale), sum = normed[i] * cosine + partner * sine;
							y = RoundBf16(sum);
							tolerance = FlipSlack(sum,(4.0 * UNIT_F32 * (fabs(normed[i] * cosine) + fabs(partner * sine))) / fmax(fabs(sum),1e-30)) +
								fabs(normed[i]) * FlipSlack(cos(angle) * scale,2.0 * FUNCTION_ERROR) + fabs(partner) * FlipSlack(sin(angle) * scale,2.0 * FUNCTION_ERROR) +
								slack[i] * fabs(cosine) + slack[other] * fabs(sine);
						}
						else
						{
							y = (normed[i] * cos(angle) + partner * sin(angle)) * scale;
							tolerance = UNIT_BF16 * fabs(y) + (slack[i] * fabs(cos(angle)) + slack[other] * fabs(sin(angle)) +
								(4.0 * FUNCTION_ERROR + 4.0 * UNIT_F32) * (fabs(normed[i]) + fabs(partner))) * scale;
						}
					}
					Observe(check,Bf16(o[(uint64_t)row * heads * OUT + head * OUT + i]),y,tolerance);
				}
			}
	}
	snprintf(shape,sizeof(shape),"rows %u, %s",rows,label);
	Report("head_rmsnorm_rope",shape,&clean,&corrupted,c->rounded == SPARK_ROPE_ROUNDING_TERMS ?
		"bf16 cos, sin and products: u (|y| + |x cos| + |p sin| + |x| + |p|) + flip slack of both normed elements" :
		c->rounded == SPARK_ROPE_ROUNDING_BF16_TRIG ?
		"bf16 cos and sin, one rounding: exact, flip slack of the fp32 sum and of cos and sin, plus both normed elements' slack" :
		"rotary span: u|y| + flip slack of the normed bf16 rounding (both elements) + (4*16+4) eps32 (|x|+|partner|), times the rope scale; "
		"elsewhere the flip slack only");
	free(normed);
	free(slack);
	SparkDeviceFree(&input);
	SparkDeviceFree(&weight);
	SparkDeviceFree(&positions);
	SparkDeviceFree(&out);
}

static void TestHeadRope(uint32_t rows, uint32_t heads, uint32_t offset, uint32_t head_stride, const char *label)
{
	static const RopeCase qwen = { 256u, 64u, 32u, 10000000.0, 1u, 0u, 0.0, 0.0, 0u, 0u, 0u, 0u };
	char text[96];
	snprintf(text,sizeof(text),"%s, rope 64, theta 1e7",label);
	TestHeadRopeCase(rows,heads,offset,head_stride,&qwen,text);
}

static uint32_t SampleIndex(uint64_t index, uint64_t total, uint64_t samples)
{
	if ( samples >= total )
		return((uint32_t)index);
	return((uint32_t)((index * 2654435761ull + 12345u) % total));
}

static void TestLinear(uint32_t rows, uint32_t K, uint32_t N, uint32_t output_f32, uint32_t projection, uint64_t samples)
{
	SparkDeviceBuffer x, w, y;
	uint16_t *xv = (uint16_t *)Shared(&x,(uint64_t)rows * K * 2u,"linear x");
	uint16_t *wv = (uint16_t *)Shared(&w,(uint64_t)N * K * 2u,"linear w");
	void *yv = Shared(&y,(uint64_t)rows * N * (output_f32 != 0u ? 4u : 2u),"linear y");
	SparkGemvParams params;
	Check clean, corrupted;
	char shape[96];
	uint64_t total = (uint64_t)rows * N, index;
	uint32_t pass, k;
	FillBf16(xv,(uint64_t)rows * K,1.0);
	FillBf16(wv,(uint64_t)N * K,1.0 / sqrt((double)K));
	memset(&params,0,sizeof(params));
	params.rows = rows;
	params.input_dimension = K;
	params.output_dimension = N;
	params.input_stride = K;
	params.output_stride = N;
	params.output_f32 = output_f32;
	params.projection = projection;
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted;
		const uint64_t poke = (uint64_t)(rows - 1u) * K + K / 2u;
		const uint16_t saved = xv[poke];
		memset(check,0,sizeof(*check));
		if ( pass == 1u )
			xv[poke] = ToBf16(Bf16(saved) + (Bf16(saved) >= 0.0f ? -64.0f : 64.0f));
		if ( !Run(SparkOpsLinear(&ops,queue,Whole(&x),Whole(&w),Whole(&y),&params),"linear") )
			break;
		xv[poke] = saved;
		for ( index = 0u; index < (samples < total ? samples : total); index++ )
		{
			const uint64_t element = SampleIndex(index,total,samples);
			const uint32_t row = (uint32_t)(element / N), n = (uint32_t)(element % N);
			double sum = 0.0, magnitude = 0.0, got;
			for ( k = 0u; k < K; k++ )
			{
				const double term = Bf16(xv[(uint64_t)row * K + k]) * Bf16(wv[(uint64_t)n * K + k]);
				sum += term;
				magnitude += fabs(term);
			}
			got = output_f32 != 0u ? ((float *)yv)[element] : Bf16(((uint16_t *)yv)[element]);
			Observe(check,got,sum,(output_f32 != 0u ? 0.0 : UNIT_BF16 * fabs(sum)) + (1.0 + UNIT_BF16) * Gamma(K) * magnitude);
		}
	}
	snprintf(shape,sizeof(shape),"rows %u, K %u -> N %u%s%s",rows,K,N,output_f32 != 0u ? ", f32 out" : "",samples < total ? ", sampled" : "");
	Report(rows > SPARK_OPS_DECODE_MAX_ROWS ? "gemm" : projection == SPARK_PROJECTION_ROW_TILES || rows > SPARK_OPS_GEMV_MAX_ROWS ? "gemm rows" : "gemv",shape,
		&clean,&corrupted,output_f32 != 0u ? "gamma_K sum|x w|: fp32 accumulation of exact bf16 products" : "u|y| + (1+u) gamma_K sum|x w|, u = 2^-8");
	SparkDeviceFree(&x);
	SparkDeviceFree(&w);
	SparkDeviceFree(&y);
}

static double E4m3(uint8_t code)
{
	const uint32_t exponent = (code >> 3u) & 15u, mantissa = code & 7u;
	const double magnitude = exponent == 0u ? ldexp((double)mantissa,-9) : ldexp(1.0 + (double)mantissa / 8.0,(int)exponent - 7);
	return((code & 0x80u) != 0u ? -magnitude : magnitude);
}

static float Fp8Block(const void *scale, uint32_t mx, uint32_t blocks, uint32_t n, uint32_t k)
{
	if ( mx != 0u )
		return((float)ldexp(1.0,(int)((const uint8_t *)scale)[(uint64_t)n * blocks + k / SPARK_MXFP8_GROUP] - 127));
	return(((const float *)scale)[(uint64_t)n * blocks + k / SPARK_FP8_SCALE_K]);
}

static void TestLinearFp8(uint32_t rows, uint32_t K, uint32_t N, uint32_t row_exact, uint64_t samples, uint32_t mx)
{
	const uint32_t blocks = mx != 0u ? K / SPARK_MXFP8_GROUP : (K + SPARK_FP8_SCALE_K - 1u) / SPARK_FP8_SCALE_K;
	const uint32_t rounded = rows > SPARK_OPS_FP8_GEMV_ROWS && row_exact == 0u ? 1u : 0u;
	const char *label = mx != 0u ? rounded != 0u ? "linear_mxfp8 blocks" : row_exact != 0u ? "linear_mxfp8 exact" : "linear_mxfp8 gemv" :
		rounded != 0u ? "linear_fp8 blocks" : row_exact != 0u ? "linear_fp8 exact" : "linear_fp8 gemv";
	SparkDeviceBuffer x, w, scale, dequant, y;
	uint16_t *xv = (uint16_t *)Shared(&x,(uint64_t)rows * K * 2u,"fp8 linear x");
	uint8_t *wv = (uint8_t *)Shared(&w,(uint64_t)N * K,"fp8 linear w");
	void *sv = Shared(&scale,(uint64_t)N * blocks * (mx != 0u ? 1u : sizeof(float)),"fp8 linear scale");
	uint16_t *yv = (uint16_t *)Shared(&y,(uint64_t)rows * N * 2u,"fp8 linear y");
	SparkGemvParams params;
	Check clean, corrupted;
	char shape[96];
	uint64_t total = (uint64_t)rows * N, index;
	uint32_t pass, k;
	Shared(&dequant,(uint64_t)N * K * 2u,"fp8 linear dequant");
	FillBf16(xv,(uint64_t)rows * K,1.0);
	for ( index = 0u; index < (uint64_t)N * K; index++ )
	{
		uint8_t code = (uint8_t)(NextRandom() & 0xffu);
		wv[index] = (code & 0x7fu) == 0x7fu ? (uint8_t)(code ^ 1u) : code;
	}
	for ( index = 0u; index < (uint64_t)N * blocks; index++ )
		if ( mx != 0u )
			((uint8_t *)sv)[index] = (uint8_t)(116u + NextRandom() % 4u);
		else
			((float *)sv)[index] = (float)ldexp(1.0 + 0.5 * (double)(NextRandom() % 1024u) / 1024.0,-8 - (int)(NextRandom() % 4u));
	memset(&params,0,sizeof(params));
	params.rows = rows;
	params.input_dimension = K;
	params.output_dimension = N;
	params.input_stride = K;
	params.output_stride = N;
	params.projection = SPARK_PROJECTION_ROW_TILES;
	params.row_exact = row_exact;
	params.scale_stride = blocks;
	params.scale_group = mx != 0u ? SPARK_MXFP8_GROUP : 0u;
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted;
		const uint64_t poke = (uint64_t)(rows - 1u) * K + K / 2u;
		const uint16_t saved = xv[poke];
		memset(check,0,sizeof(*check));
		if ( pass == 1u )
			xv[poke] = ToBf16(Bf16(saved) + (Bf16(saved) >= 0.0f ? -64.0f : 64.0f));
		if ( !Run(SparkOpsLinearFp8(&ops,queue,Whole(&x),Whole(&w),Whole(&scale),Whole(&dequant),Whole(&y),&params),"linear fp8") )
			break;
		xv[poke] = saved;
		if ( pass == 0u && rounded != 0u )
		{
			uint64_t wrong = 0u;
			for ( index = 0u; index < (uint64_t)N * K; index++ )
				if ( ((const uint16_t *)dequant.host)[index] != ToBf16((float)E4m3(wv[index])) )
					wrong++;
			if ( wrong != 0u )
			{
				printf("FAIL %s: %llu of %llu weights are not bf16(e4m3)\n",label,(unsigned long long)wrong,(unsigned long long)N * K);
				failures++;
			}
		}
		for ( index = 0u; index < (samples < total ? samples : total); index++ )
		{
			const uint64_t element = SampleIndex(index,total,samples);
			const uint32_t row = (uint32_t)(element / N), n = (uint32_t)(element % N);
			double sum = 0.0, magnitude = 0.0;
			for ( k = 0u; k < K; k++ )
			{
				const float block = Fp8Block(sv,mx,blocks,n,k);
				const double weight = E4m3(wv[(uint64_t)n * K + k]) * block;
				const double term = Bf16(xv[(uint64_t)row * K + k]) * weight;
				sum += term;
				magnitude += fabs(term);
			}
			Observe(check,Bf16(yv[element]),sum,UNIT_BF16 * fabs(sum) + (1.0 + UNIT_BF16) * Gamma(K + K / SPARK_FP8_CHUNK + 2u) * magnitude);
		}
	}
	snprintf(shape,sizeof(shape),"rows %u, K %u -> N %u%s%s",rows,K,N,rounded != 0u ? ", scale per block after the sum" : mx != 0u ? ", UE8M0 per 32" :
		", per-chunk scale", samples < total ? ", sampled" : "");
	Report(label,shape,&clean,&corrupted,"u|y| + (1+u) gamma_(K + K/16 + 2) sum|x w s|, u = 2^-8");
	SparkDeviceFree(&x);
	SparkDeviceFree(&w);
	SparkDeviceFree(&scale);
	SparkDeviceFree(&dequant);
	SparkDeviceFree(&y);
}

static void TestLinearRowIndependence(uint32_t rows, uint32_t other_rows, uint32_t K, uint32_t N, uint32_t output_f32, uint32_t projection,
	uint32_t exact)
{
	const uint32_t width = K, element = output_f32 != 0u ? (uint32_t)sizeof(float) : (uint32_t)sizeof(uint16_t);
	const uint32_t picks[3] = { 0u, rows / 2u, rows - 1u };
	SparkDeviceBuffer x, w, y, ox, oy;
	uint16_t *xv = (uint16_t *)Shared(&x,(uint64_t)rows * width * sizeof(uint16_t),"row independence x");
	uint16_t *wv = (uint16_t *)Shared(&w,(uint64_t)N * K * sizeof(uint16_t),"row independence w");
	uint8_t *yv = (uint8_t *)Shared(&y,(uint64_t)rows * N * element,"row independence y");
	uint16_t *oxv = (uint16_t *)Shared(&ox,(uint64_t)other_rows * width * sizeof(uint16_t),"row independence other x");
	uint8_t *oyv = (uint8_t *)Shared(&oy,(uint64_t)other_rows * N * element,"row independence other y");
	SparkGemvParams params, other;
	Check clean, corrupted;
	char shape[128];
	uint32_t pick, pass, n;
	FillBf16(xv,(uint64_t)rows * width,1.0);
	FillBf16(wv,(uint64_t)N * K,1.0 / sqrt((double)K));
	memset(&params,0,sizeof(params));
	params.rows = rows;
	params.input_dimension = K;
	params.output_dimension = N;
	params.input_stride = width;
	params.output_stride = N;
	params.output_f32 = output_f32;
	params.projection = projection;
	params.row_exact = exact;
	other = params;
	other.rows = other_rows;
	memset(&clean,0,sizeof(clean));
	memset(&corrupted,0,sizeof(corrupted));
	if ( Run(SparkOpsLinear(&ops,queue,Whole(&x),Whole(&w),Whole(&y),&params),"row independence batch") )
		for ( pick = 0u; pick < 3u; pick++ )
			for ( pass = 0u; pass < 2u; pass++ )
			{
				Check *check = pass == 0u ? &clean : &corrupted;
				const uint32_t slot = (picks[pick] * 7u + 3u) % other_rows;
				FillBf16(oxv,(uint64_t)other_rows * width,1.0);
				memcpy(oxv + (uint64_t)slot * width,xv + (uint64_t)picks[pick] * width,(size_t)width * sizeof(uint16_t));
				if ( pass == 1u )
					oxv[(uint64_t)slot * width + K / 3u] = ToBf16(Bf16(oxv[(uint64_t)slot * width + K / 3u]) >= 0.0f ? -2.0f : 2.0f);
				if ( !Run(SparkOpsLinear(&ops,queue,Whole(&ox),Whole(&w),Whole(&oy),&other),"row independence other batch") )
					break;
				for ( n = 0u; n < N; n++ )
					Observe(check,memcmp(yv + ((uint64_t)picks[pick] * N + n) * element,oyv + ((uint64_t)slot * N + n) * element,element) == 0 ? 0.0 : 1.0,
						0.0,0.0);
			}
	snprintf(shape,sizeof(shape),"rows %u vs %u, K %u -> N %u%s%s%s",rows,other_rows,K,N,output_f32 != 0u ? ", f32 out" : "",
		projection == SPARK_PROJECTION_ROW_TILES ? ", row tiles" : "",exact != 0u ? ", row-exact" : "");
	Report("linear row independence",shape,&clean,&corrupted,"exact: a row's output bits do not depend on the other rows or the row count");
	SparkDeviceFree(&x);
	SparkDeviceFree(&w);
	SparkDeviceFree(&y);
	SparkDeviceFree(&ox);
	SparkDeviceFree(&oy);
}

static double GeluTanh(double x)
{
	const double cube = x * x * x;
	return(0.5 * x * (1.0 + tanh(0.7978845608028654 * (x + 0.044715 * cube))));
}

static void TestGeluMul(uint32_t rows)
{
	enum { DIM = 2112 };
	SparkDeviceBuffer input, output;
	uint16_t *in = (uint16_t *)Shared(&input,(uint64_t)rows * 2u * DIM * sizeof(uint16_t),"gelu input");
	uint16_t *out = (uint16_t *)Shared(&output,(uint64_t)rows * DIM * sizeof(uint16_t),"gelu output");
	SparkSiluMulParams params;
	Check clean, corrupted;
	char shape[64];
	uint32_t pass, row, i;
	FillBf16(in,(uint64_t)rows * 2u * DIM,2.0);
	params.rows = rows;
	params.dimension = DIM;
	params.input_stride = 2u * DIM;
	params.output_stride = DIM;
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted;
		const uint64_t poke = (uint64_t)(rows - 1u) * 2u * DIM + DIM + 777u;
		const uint16_t saved = in[poke];
		memset(check,0,sizeof(*check));
		if ( pass == 1u )
			in[poke] = ToBf16(Bf16(saved) * -1.0f + 1.0f);
		if ( !Run(SparkOpsGatedMul(&ops,queue,Whole(&input),Whole(&output),&params,SPARK_GATED_GELU_TANH),"gelu_tanh_mul") )
			break;
		in[poke] = saved;
		for ( row = 0u; row < rows; row++ )
			for ( i = 0u; i < DIM; i++ )
			{
				const double gate = Bf16(in[(uint64_t)row * 2u * DIM + i]), up = Bf16(in[(uint64_t)row * 2u * DIM + DIM + i]);
				const double activated = GeluTanh(gate), y = RoundBf16(activated) * up;
				const double error = 0.5 * fabs(gate) * (FUNCTION_ERROR + 8.0 * UNIT_F32) + 8.0 * UNIT_F32 * fabs(activated);
				const double flip = fmax(fabs(RoundBf16(activated - error) - RoundBf16(activated)),fabs(RoundBf16(activated + error) - RoundBf16(activated)));
				const double tolerance = UNIT_BF16 * fabs(y) + fabs(up) * flip + 3.0 * UNIT_F32 * fabs(y);
				Observe(check,Bf16(out[(uint64_t)row * DIM + i]),y,tolerance);
			}
	}
	snprintf(shape,sizeof(shape),"rows %u, 2112 gate | 2112 up",rows);
	Report("gelu_tanh_mul",shape,&clean,&corrupted,"u|y| + |up| flip slack of bf16(gelu) for an absolute error 0.5|g|(16+8) eps32 + 8 eps32 |gelu| (the 1 + tanh cancellation) + 3 eps32 |y|");
	SparkDeviceFree(&input);
	SparkDeviceFree(&output);
}

static void TestGatedMulRouted(uint32_t routes, uint32_t activation)
{
	enum { DIM = 704 };
	const char *label = activation == SPARK_GATED_GELU_TANH ? "gelu_tanh_mul_routed" : activation == SPARK_GATED_SILU_CLAMP ? "silu_clamp_mul_routed" :
		activation == SPARK_GATED_SILU_GATE_LIMIT ? "silu_gate_limit_mul_routed" : "silu_mul_routed";
	const double limit = activation == SPARK_GATED_SILU_CLAMP || activation == SPARK_GATED_SILU_GATE_LIMIT ? 4.0 : INFINITY;
	SparkDeviceBuffer input, weights, output;
	uint16_t *in = (uint16_t *)Shared(&input,(uint64_t)routes * 2u * DIM * sizeof(uint16_t),"routed gate | up");
	float *w = (float *)Shared(&weights,(uint64_t)routes * sizeof(float),"route weights");
	uint16_t *out = (uint16_t *)Shared(&output,(uint64_t)routes * DIM * sizeof(uint16_t),"routed activation");
	SparkSiluMulParams params;
	Check clean, corrupted;
	char shape[64];
	uint32_t pass, row, i;
	FillBf16(in,(uint64_t)routes * 2u * DIM,activation == SPARK_GATED_SILU_GATE_LIMIT ? 6.0 : activation == SPARK_GATED_SILU_CLAMP ? 3.0 : 2.0);
	for ( row = 0u; row < routes; row++ )
		w[row] = (float)(0.05 + 0.3 * Uniform());
	memset(&params,0,sizeof(params));
	params.rows = routes;
	params.dimension = DIM;
	params.input_stride = 2u * DIM;
	params.output_stride = DIM;
	params.limit = (float)limit;
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted;
		const uint32_t poke = routes - 1u;
		const float saved = w[poke];
		memset(check,0,sizeof(*check));
		if ( pass == 1u )
			w[poke] = saved * 3.0f;
		if ( !Run(SparkOpsGatedMulRouted(&ops,queue,Whole(&input),Whole(&weights),Whole(&output),&params,activation),label) )
			break;
		w[poke] = saved;
		for ( row = 0u; row < routes; row++ )
			for ( i = 0u; i < DIM; i++ )
			{
				const double gate = Bf16(in[(uint64_t)row * 2u * DIM + i]), up = Bf16(in[(uint64_t)row * 2u * DIM + DIM + i]), weight = w[row];
				if ( activation == SPARK_GATED_GELU_TANH )
				{
					const double activated = GeluTanh(gate), y = RoundBf16(activated) * up * weight;
					const double error = 0.5 * fabs(gate) * (FUNCTION_ERROR + 8.0 * UNIT_F32) + 8.0 * UNIT_F32 * fabs(activated);
					const double flip = fmax(fabs(RoundBf16(activated - error) - RoundBf16(activated)),fabs(RoundBf16(activated + error) - RoundBf16(activated)));
					Observe(check,Bf16(out[(uint64_t)row * DIM + i]),y,UNIT_BF16 * fabs(y) + fabs(up * weight) * flip + 4.0 * UNIT_F32 * fabs(y));
				}
				else
				{
					const double activated = activation == SPARK_GATED_SILU_GATE_LIMIT ? Silu(fmin(gate,limit)) : fmin(Silu(gate),limit);
					const double y = activated * fmin(fmax(up,-limit),limit) * weight;
					Observe(check,Bf16(out[(uint64_t)row * DIM + i]),y,UNIT_BF16 * fabs(y) + (3.0 * FUNCTION_ERROR + 2.0 * UNIT_F32) * fabs(y));
				}
			}
	}
	snprintf(shape,sizeof(shape),"%u routes, 704 gate | 704 up, route weights%s",routes,isfinite(limit) ? ", limit 4" : "");
	Report(label,shape,&clean,&corrupted,activation == SPARK_GATED_GELU_TANH ?
		"the gelu_tanh_mul bound with the route weight folded in: u|y| + |up w| flip slack + 4 eps32 |y|" : "u|y| + (3*16 + 2) eps32 |y|");
	SparkDeviceFree(&input);
	SparkDeviceFree(&weights);
	SparkDeviceFree(&output);
}

static void TestScaleAndSoftcap(void)
{
	enum { COUNT = 3u * 2816u, LOGITS = 4096u };
	SparkDeviceBuffer rows, logits;
	uint16_t *x = (uint16_t *)Shared(&rows,COUNT * sizeof(uint16_t),"scale rows");
	float *z = (float *)Shared(&logits,LOGITS * sizeof(float),"softcap logits");
	uint16_t *saved = (uint16_t *)malloc(COUNT * sizeof(uint16_t));
	float *saved_logits = (float *)malloc(LOGITS * sizeof(float));
	Check clean, corrupted;
	uint32_t pass, i;
	FillBf16(x,COUNT,1.0);
	for ( i = 0u; i < LOGITS; i++ )
		z[i] = (float)(40.0 * Normal());
	memcpy(saved,x,COUNT * sizeof(uint16_t));
	memcpy(saved_logits,z,LOGITS * sizeof(float));
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted;
		memset(check,0,sizeof(*check));
		memcpy(x,saved,COUNT * sizeof(uint16_t));
		if ( pass == 1u )
			x[1234] = ToBf16(Bf16(x[1234]) + 3.0f);
		if ( !Run(SparkOpsScaleRows(&ops,queue,Whole(&rows),COUNT,53.0f),"scale_rows") )
			break;
		for ( i = 0u; i < COUNT; i++ )
			Observe(check,Bf16(x[i]),RoundBf16(Bf16(saved[i]) * 53.0),UNIT_BF16 * fabs(Bf16(saved[i]) * 53.0) * 1e-3);
	}
	Report("scale_rows","3 rows x 2816, times 53",&clean,&corrupted,"exact: bf16 x times 53 is exact in fp32, then one rounding");
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted;
		memset(check,0,sizeof(*check));
		memcpy(z,saved_logits,LOGITS * sizeof(float));
		if ( pass == 1u )
			z[77] += 9.0f;
		if ( !Run(SparkOpsSoftcap(&ops,queue,Whole(&logits),LOGITS,30.0f,0.0f),"softcap") )
			break;
		for ( i = 0u; i < LOGITS; i++ )
		{
			const double y = 30.0 * tanh((double)saved_logits[i] / 30.0);
			Observe(check,z[i],y,(2.0 * FUNCTION_ERROR + 2.0 * UNIT_F32) * fabs(y) + 30.0 * UNIT_F32);
		}
	}
	Report("softcap_rows","4096 fp32 logits, cap 30",&clean,&corrupted,"(2*16+2) eps32 |y| + 30 eps32");
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted;
		const float multiply = 0.19611613513818404f;
		memset(check,0,sizeof(*check));
		memcpy(z,saved_logits,LOGITS * sizeof(float));
		if ( pass == 1u )
			z[77] += 9.0f;
		if ( !Run(SparkOpsSoftcap(&ops,queue,Whole(&logits),LOGITS,20.0f,multiply),"softcap scaled") )
			break;
		for ( i = 0u; i < LOGITS; i++ )
		{
			const double scaled = (double)saved_logits[i] * multiply, y = 20.0 * tanh(scaled / 20.0);
			Observe(check,z[i],y,(2.0 * FUNCTION_ERROR + 2.0 * UNIT_F32) * fabs(y) + UNIT_F32 * fabs(scaled) + 20.0 * UNIT_F32);
		}
	}
	Report("softcap_rows","4096 fp32 logits, times 0.196, cap 20",&clean,&corrupted,"(2*16+2) eps32 |y| + eps32 |z m| + 20 eps32");
	free(saved);
	free(saved_logits);
	SparkDeviceFree(&rows);
	SparkDeviceFree(&logits);
}

static uint64_t SampleSplitMix(uint64_t value)
{
	value += 0x9e3779b97f4a7c15ull;
	value = (value ^ (value >> 30u)) * 0xbf58476d1ce4e5b9ull;
	value = (value ^ (value >> 27u)) * 0x94d049bb133111ebull;
	return(value ^ (value >> 31u));
}

static double SampleScore(float logit, float inverse_temperature, uint64_t seed, uint32_t position, uint32_t token)
{
	const uint64_t bits = SampleSplitMix(seed ^ SampleSplitMix(((uint64_t)position << 32u) | token));
	const double uniform = ((double)(uint32_t)(bits >> 40u) + 0.5) / 16777216.0;
	return((double)logit * inverse_temperature - log(-log(uniform)));
}

static uint32_t SampleBefore(const float *logits, uint32_t a, uint32_t b)
{
	return(logits[a] > logits[b] || (logits[a] == logits[b] && a < b) ? 1u : 0u);
}

static void SampleOrder(const float *logits, uint32_t vocabulary, uint32_t *order)
{
	uint32_t i, j;
	for ( i = 0u; i < vocabulary; i++ )
		order[i] = i;
	for ( i = 1u; i < vocabulary; i++ )
		for ( j = i; j > 0u && SampleBefore(logits,order[j],order[j - 1u]) != 0u; j-- )
		{
			const uint32_t swap = order[j];
			order[j] = order[j - 1u];
			order[j - 1u] = swap;
		}
}

static uint32_t SampleBestIn(const float *logits, const uint8_t *allowed, uint32_t vocabulary, const SparkSampleRow *rule, double *best_score)
{
	uint32_t token, best = 0xffffffffu;
	*best_score = -INFINITY;
	for ( token = 0u; token < vocabulary; token++ )
	{
		const double score = SampleScore(logits[token],rule->inverse_temperature,rule->seed,rule->position,token);
		if ( allowed[token] == 2u && score > *best_score )
		{
			*best_score = score;
			best = token;
		}
	}
	return(best);
}

static void TestSampleRows(void)
{
	enum { VOCAB = 3000u, ROWS = 12u, STRIDE = 3072u, DRAWS = 6000u, SMALL = 6u };
	static const float small_logits[SMALL] = { 2.0f, 1.3f, 0.6f, 0.1f, -0.7f, -1.5f };
	SparkDeviceBuffer logits_buffer, rows_buffer, tokens_buffer, chosen_buffer, logprobs_buffer;
	float *logits = (float *)Shared(&logits_buffer,(uint64_t)DRAWS * STRIDE * sizeof(float),"sample logits");
	SparkSampleRow *rows = (SparkSampleRow *)Shared(&rows_buffer,(uint64_t)DRAWS * sizeof(SparkSampleRow),"sample rows");
	uint32_t *tokens = (uint32_t *)Shared(&tokens_buffer,(uint64_t)DRAWS * sizeof(uint32_t),"sample tokens");
	float *chosen = (float *)Shared(&chosen_buffer,(uint64_t)DRAWS * sizeof(float),"sample chosen logits");
	SparkSampleLogprob *logprobs = (SparkSampleLogprob *)Shared(&logprobs_buffer,(uint64_t)DRAWS * SPARK_SAMPLE_MAX_LOGPROBS * sizeof(SparkSampleLogprob),
		"sample logprobs");
	uint32_t *order = (uint32_t *)malloc(VOCAB * sizeof(uint32_t)), *first = (uint32_t *)malloc(ROWS * sizeof(uint32_t));
	uint8_t *allowed = (uint8_t *)malloc(VOCAB);
	uint32_t counts[SMALL];
	SparkSampleParams params;
	const uint64_t rng_saved = rng_state;
	uint32_t row, token, index, bad = 0u;
	double lse, total, chi = 0.0, best;
	for ( row = 0u; row < ROWS; row++ )
	{
		for ( token = 0u; token < VOCAB; token++ )
			logits[(uint64_t)row * STRIDE + token] = (float)(3.0 * Normal());
		memset(&rows[row],0,sizeof(rows[row]));
		rows[row].head_row = row;
		rows[row].position = 1000u + row;
		rows[row].seed = 0x5eed0000ull + row;
	}
	logits[(uint64_t)STRIDE + 7u] = logits[(uint64_t)STRIDE + 3u] = 40.0f;
	rows[1].logprobs = 6u;
	rows[2].inverse_temperature = 1.0f;
	rows[2].top_k = 1u;
	for ( row = 3u; row < 6u; row++ )
		rows[row].inverse_temperature = 1.0f;
	rows[6].inverse_temperature = 1.0f / 0.7f;
	rows[6].top_k = 50u;
	rows[7].inverse_temperature = 1.0f;
	rows[7].nucleus = 0.9f;
	rows[8].inverse_temperature = 1.0f / 0.6f;
	rows[8].nucleus = 0.5f;
	rows[8].top_k = 40u;
	rows[9].inverse_temperature = 1.0f;
	rows[9].nucleus = 0.95f;
	rows[9].logprobs = 21u;
	rows[10].inverse_temperature = 2.0f;
	rows[11].inverse_temperature = 1.0f;
	rows[11].top_k = VOCAB;
	memset(&params,0,sizeof(params));
	params.rows = ROWS;
	params.vocabulary = VOCAB;
	params.logit_stride = STRIDE;
	params.logit_rows = ROWS;
	if ( !Run(SparkOpsSampleRows(&ops,queue,Whole(&logits_buffer),Whole(&rows_buffer),Whole(&tokens_buffer),Whole(&chosen_buffer),
		Whole(&logprobs_buffer),&params),"sample rows") )
		return;
	memcpy(first,tokens,ROWS * sizeof(uint32_t));
	for ( row = 0u; row < ROWS; row++ )
	{
		const float *v = logits + (uint64_t)row * STRIDE;
		const SparkSampleRow *rule = &rows[row];
		uint32_t kept = VOCAB;
		SampleOrder(v,VOCAB,order);
		memset(allowed,2,VOCAB);
		if ( rule->top_k != 0u && rule->top_k < VOCAB )
		{
			for ( index = rule->top_k; index < VOCAB; index++ )
				allowed[order[index]] = 0u;
			kept = rule->top_k;
		}
		if ( rule->nucleus != 0.0f )
		{
			double mass = 0.0, running = 0.0;
			for ( index = 0u; index < kept; index++ )
				mass += exp((double)(v[order[index]] - v[order[0]]) * rule->inverse_temperature);
			for ( index = 0u; index < kept; index++ )
			{
				const double before = running;
				running += exp((double)(v[order[index]] - v[order[0]]) * rule->inverse_temperature);
				if ( before >= rule->nucleus * mass * (1.0 + 1e-6) )
					allowed[order[index]] = 0u;
				else if ( before >= rule->nucleus * mass * (1.0 - 1e-6) )
					allowed[order[index]] = 1u;
			}
		}
		if ( tokens[row] >= VOCAB || chosen[row] != v[tokens[row]] )
		{
			printf("FAIL sample row %u: token %u, chosen logit %g\n",row,tokens[row],tokens[row] < VOCAB ? chosen[row] : 0.0f);
			bad++;
			continue;
		}
		if ( rule->inverse_temperature == 0.0f || rule->top_k == 1u )
		{
			if ( tokens[row] != order[0] )
			{
				printf("FAIL sample row %u: greedy picked %u, the argmax is %u (ties to the lowest token)\n",row,tokens[row],order[0]);
				bad++;
			}
		}
		else if ( allowed[tokens[row]] == 0u )
		{
			printf("FAIL sample row %u: token %u lies outside top-k %u / top-p %g\n",row,tokens[row],rule->top_k,rule->nucleus);
			bad++;
		}
		else
		{
			const uint32_t host = SampleBestIn(v,allowed,VOCAB,rule,&best);
			const double score = SampleScore(v[tokens[row]],rule->inverse_temperature,rule->seed,rule->position,tokens[row]);
			if ( score < best - 1e-4 * (fabs(best) + 1.0) )
			{
				printf("FAIL sample row %u: Gumbel-max picked %u (score %.7f), the host's best is %u (score %.7f)\n",row,tokens[row],score,host,best);
				bad++;
			}
		}
		if ( rule->logprobs != 0u )
		{
			total = 0.0;
			for ( token = 0u; token < VOCAB; token++ )
				total += exp((double)v[token] - (double)v[order[0]]);
			lse = (double)v[order[0]] + log(total);
			for ( index = 0u; index < rule->logprobs; index++ )
			{
				const SparkSampleLogprob *entry = &logprobs[(uint64_t)row * SPARK_SAMPLE_MAX_LOGPROBS + index];
				const uint32_t expected = index == 0u ? tokens[row] : order[index - 1u];
				if ( entry->token != expected || fabs((double)entry->logprob - ((double)v[expected] - lse)) > 1e-4 )
				{
					printf("FAIL sample row %u logprob %u: token %u logprob %g, expected %u and %g\n",row,index,entry->token,entry->logprob,expected,
						(double)v[expected] - lse);
					bad++;
				}
			}
		}
	}
	if ( Run(SparkOpsSampleRows(&ops,queue,Whole(&logits_buffer),Whole(&rows_buffer),Whole(&tokens_buffer),Whole(&chosen_buffer),
		Whole(&logprobs_buffer),&params),"sample rows again") && memcmp(first,tokens,ROWS * sizeof(uint32_t)) != 0 )
	{
		printf("FAIL sample rows: a second run with the same seeds and positions picked different tokens\n");
		bad++;
	}
	for ( row = 0u; row < DRAWS; row++ )
	{
		memcpy(logits + (uint64_t)row * STRIDE,small_logits,sizeof(small_logits));
		memset(&rows[row],0,sizeof(rows[row]));
		rows[row].head_row = row;
		rows[row].position = row;
		rows[row].seed = 0x7u;
		rows[row].inverse_temperature = 1.0f;
	}
	params.rows = params.logit_rows = DRAWS;
	params.vocabulary = SMALL;
	memset(counts,0,sizeof(counts));
	if ( Run(SparkOpsSampleRows(&ops,queue,Whole(&logits_buffer),Whole(&rows_buffer),Whole(&tokens_buffer),Whole(&chosen_buffer),
		Whole(&logprobs_buffer),&params),"sample distribution") )
	{
		total = 0.0;
		for ( token = 0u; token < SMALL; token++ )
			total += exp((double)small_logits[token]);
		for ( row = 0u; row < DRAWS; row++ )
			if ( tokens[row] < SMALL )
				counts[tokens[row]]++;
		for ( token = 0u; token < SMALL; token++ )
		{
			const double expected = DRAWS * exp((double)small_logits[token]) / total;
			chi += ((double)counts[token] - expected) * ((double)counts[token] - expected) / expected;
		}
		if ( chi > 20.5 )
		{
			printf("FAIL sample distribution: chi-square %.2f over %u draws (5 degrees of freedom, p < 0.001)\n",chi,DRAWS);
			bad++;
		}
	}
	failures += (int)bad;
	if ( receipt != 0 )
		fprintf(receipt,"%s{\"op\":\"sample_rows\",\"shape\":\"%u rows x %u tokens; %u draws x %u tokens\",\"outside\":%u,\"chi_square\":%.4g,"
			"\"tolerance\":\"greedy exact; Gumbel-max within 1e-4 of the host's best score in top-k and top-p; logprobs within 1e-4; chi-square < 20.5\","
			"\"pass\":%s}",ftell(receipt) > 2 ? ",\n" : "",(uint32_t)ROWS,(uint32_t)VOCAB,(uint32_t)DRAWS,(uint32_t)SMALL,bad,chi,bad == 0u ? "true" : "false");
	printf("%s sample_rows: greedy ties, Gumbel-max within top-k and top-p, logprobs, determinism, chi-square %.2f\n",bad == 0u ? "PASS" : "FAIL",chi);
	rng_state = rng_saved;
	free(order);
	free(first);
	free(allowed);
	SparkDeviceFree(&logits_buffer);
	SparkDeviceFree(&rows_buffer);
	SparkDeviceFree(&tokens_buffer);
	SparkDeviceFree(&chosen_buffer);
	SparkDeviceFree(&logprobs_buffer);
}

static void TestRoutesNonFinite(void)
{
	enum { EXPERTS = 128u, TOP = 8u, ROWS = 3u };
	SparkDeviceBuffer logits, scale, experts, weights, pinned;
	uint16_t *l = (uint16_t *)Shared(&logits,(uint64_t)ROWS * EXPERTS * sizeof(uint16_t),"non-finite route logits");
	float *sc = (float *)Shared(&scale,EXPERTS * sizeof(float),"non-finite expert scale");
	uint32_t *e = (uint32_t *)Shared(&experts,(uint64_t)ROWS * TOP * sizeof(uint32_t),"non-finite route experts");
	uint32_t *pin = (uint32_t *)Shared(&pinned,(uint64_t)ROWS * TOP * sizeof(uint32_t),"non-finite pinned experts");
	SparkTensor pinned_tensor = Whole(&pinned);
	SparkRouteParams params;
	uint32_t row, k, j, error, valid = 1u, mode;
	Shared(&weights,(uint64_t)ROWS * TOP * sizeof(float),"non-finite route weights");
	FillBf16(l,(uint64_t)ROWS * EXPERTS,2.0);
	for ( k = 0u; k < EXPERTS; k++ )
		sc[k] = 1.0f;
	for ( row = 0u; row < ROWS; row++ )
		for ( k = 0u; k < TOP; k++ )
			pin[row * TOP + k] = (row * 11u + k * 5u) % EXPERTS;
	l[1u * EXPERTS + 5u] = 0x7fc0u;
	l[2u * EXPERTS + 9u] = 0x7f80u;
	memset(&params,0,sizeof(params));
	params.experts = EXPERTS;
	params.top_k = TOP;
	params.logit_stride = EXPERTS;
	for ( mode = 0u; mode < 2u; mode++ )
	{
		const char *name = mode == 0u ? "route_topk" : "route_pinned";
		params.rows = 1u;
		SparkDeviceOpsTakeError(&ops,&error);
		if ( !Run(SparkOpsRouteTopk(&ops,queue,Whole(&logits),Whole(&scale),mode != 0u ? &pinned_tensor : 0,Whole(&experts),Whole(&weights),&params),name) )
			continue;
		SparkDeviceOpsTakeError(&ops,&error);
		if ( error != 0u )
		{
			printf("FAIL %-22s finite logits raised the device error word (%u)\n",name,error);
			failures++;
		}
		params.rows = ROWS;
		memset(e,0xff,(size_t)ROWS * TOP * sizeof(uint32_t));
		if ( !Run(SparkOpsRouteTopk(&ops,queue,Whole(&logits),Whole(&scale),mode != 0u ? &pinned_tensor : 0,Whole(&experts),Whole(&weights),&params),name) )
			continue;
		SparkDeviceOpsTakeError(&ops,&error);
		for ( row = 0u; row < ROWS; row++ )
			for ( k = 0u; k < TOP; k++ )
			{
				valid &= e[row * TOP + k] < EXPERTS ? 1u : 0u;
				for ( j = 0u; j < k; j++ )
					valid &= e[row * TOP + k] != e[row * TOP + j] ? 1u : 0u;
			}
		if ( error < 2u || error > ROWS || valid == 0u )
		{
			printf("FAIL %-22s a NaN or +Inf logit: error word %u (expected row 1 or 2), experts %s\n",name,error,
				valid != 0u ? "distinct and in range" : "OUT OF RANGE OR REPEATED");
			failures++;
		}
		else
			printf("PASS %-22s a NaN or +Inf logit raises the device error word for row %u; every row still picks %u distinct experts in range\n",name,
				error - 1u,TOP);
	}
	SparkDeviceFree(&logits);
	SparkDeviceFree(&scale);
	SparkDeviceFree(&experts);
	SparkDeviceFree(&weights);
	SparkDeviceFree(&pinned);
}

static void TestRoutesPinned(uint32_t rows)
{
	enum { EXPERTS = 128u, TOP = 8u };
	SparkDeviceBuffer logits, scale, pinned, experts, weights;
	uint16_t *l = (uint16_t *)Shared(&logits,(uint64_t)rows * EXPERTS * sizeof(uint16_t),"pinned logits");
	float *sc = (float *)Shared(&scale,EXPERTS * sizeof(float),"pinned scale");
	uint32_t *pv = (uint32_t *)Shared(&pinned,(uint64_t)rows * TOP * sizeof(uint32_t),"pinned experts");
	uint32_t *e = (uint32_t *)Shared(&experts,(uint64_t)rows * TOP * sizeof(uint32_t),"pinned out experts");
	float *wt = (float *)Shared(&weights,(uint64_t)rows * TOP * sizeof(float),"pinned weights");
	SparkTensor pin = Whole(&pinned);
	SparkRouteParams params;
	Check clean, corrupted;
	char shape[64];
	uint32_t pass, row, k, x;
	FillBf16(l,(uint64_t)rows * EXPERTS,2.0);
	for ( x = 0u; x < EXPERTS; x++ )
		sc[x] = (float)(0.5 + Uniform());
	for ( row = 0u; row < rows; row++ )
		for ( k = 0u; k < TOP; k++ )
			pv[row * TOP + k] = (row * 37u + (TOP - k) * 13u) % EXPERTS;
	memset(&params,0,sizeof(params));
	params.rows = rows;
	params.experts = EXPERTS;
	params.top_k = TOP;
	params.width = 1u;
	params.logit_stride = EXPERTS;
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted;
		const uint32_t poke = (rows - 1u) * EXPERTS + pv[(rows - 1u) * TOP + 2u];
		const uint16_t saved = l[poke];
		memset(check,0,sizeof(*check));
		if ( pass == 1u )
			l[poke] = ToBf16(Bf16(saved) + 1.0f);
		if ( !Run(SparkOpsRouteTopk(&ops,queue,Whole(&logits),Whole(&scale),&pin,Whole(&experts),Whole(&weights),&params),"route_topk pinned") )
			break;
		l[poke] = saved;
		for ( row = 0u; row < rows; row++ )
		{
			double best = -INFINITY, total = 0.0, probability[EXPERTS], picked = 0.0;
			for ( x = 0u; x < EXPERTS; x++ )
				best = fmax(best,Bf16(l[row * EXPERTS + x]));
			for ( x = 0u; x < EXPERTS; x++ )
				total += (probability[x] = exp(Bf16(l[row * EXPERTS + x]) - best));
			for ( k = 0u; k < TOP; k++ )
				picked += probability[pv[row * TOP + k]] / total;
			for ( k = 0u; k < TOP; k++ )
			{
				const uint32_t chosen = pv[row * TOP + k];
				const double weight = probability[chosen] / total / picked * sc[chosen];
				Observe(check,e[row * TOP + k] == chosen ? 0.0 : 1.0,0.0,0.0);
				Observe(check,wt[row * TOP + k],weight,(TOP + EXPERTS + 2.0 * FUNCTION_ERROR / UNIT_F32 + 8.0) * UNIT_F32 * fabs(weight));
			}
		}
	}
	snprintf(shape,sizeof(shape),"rows %u, 128 experts, 8 pinned",rows);
	Report("route_pinned",shape,&clean,&corrupted,"experts copied; weights of the pinned experts (k + E + 2*16 + 8) eps32 relative");
	SparkDeviceFree(&logits);
	SparkDeviceFree(&scale);
	SparkDeviceFree(&pinned);
	SparkDeviceFree(&experts);
	SparkDeviceFree(&weights);
}

static void TestRoutes(uint32_t rows)
{
	enum { EXPERTS = 128u, TOP = 8u, WIDTH = 2816u };
	SparkDeviceBuffer logits, scale, experts, weights, outputs, combined;
	uint16_t *l = (uint16_t *)Shared(&logits,(uint64_t)rows * EXPERTS * sizeof(uint16_t),"route logits");
	float *sc = (float *)Shared(&scale,EXPERTS * sizeof(float),"expert scale");
	uint32_t *e = (uint32_t *)Shared(&experts,(uint64_t)rows * TOP * sizeof(uint32_t),"route experts");
	float *wt = (float *)Shared(&weights,(uint64_t)rows * TOP * sizeof(float),"route weights");
	uint16_t *eo = (uint16_t *)Shared(&outputs,(uint64_t)rows * TOP * WIDTH * sizeof(uint16_t),"expert outputs");
	uint16_t *co = (uint16_t *)Shared(&combined,(uint64_t)rows * WIDTH * sizeof(uint16_t),"combined");
	SparkRouteParams params;
	Check clean, corrupted;
	char shape[64];
	uint32_t pass, row, k, x, i;
	FillBf16(l,(uint64_t)rows * EXPERTS,2.0);
	FillBf16(eo,(uint64_t)rows * TOP * WIDTH,1.0);
	for ( i = 0u; i < EXPERTS; i++ )
		sc[i] = (float)(0.5 + Uniform());
	memset(&params,0,sizeof(params));
	params.rows = rows;
	params.experts = EXPERTS;
	params.top_k = TOP;
	params.width = WIDTH;
	params.logit_stride = EXPERTS;
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted;
		const uint32_t poke = (rows - 1u) * EXPERTS + 5u;
		const uint16_t saved = l[poke];
		memset(check,0,sizeof(*check));
		if ( pass == 1u )
			l[poke] = ToBf16(9.0f);
		if ( !Run(SparkOpsRouteTopk(&ops,queue,Whole(&logits),Whole(&scale),0,Whole(&experts),Whole(&weights),&params),"route_topk") )
			break;
		l[poke] = saved;
		for ( row = 0u; row < rows; row++ )
		{
			double best = -INFINITY, total = 0.0, probability[EXPERTS], picked = 0.0;
			uint32_t chosen[TOP], taken[EXPERTS];
			memset(taken,0,sizeof(taken));
			for ( x = 0u; x < EXPERTS; x++ )
				best = fmax(best,Bf16(l[row * EXPERTS + x]));
			for ( x = 0u; x < EXPERTS; x++ )
				total += (probability[x] = exp(Bf16(l[row * EXPERTS + x]) - best));
			for ( k = 0u; k < TOP; k++ )
			{
				uint32_t winner = 0u;
				double value = -1.0;
				for ( x = 0u; x < EXPERTS; x++ )
					if ( taken[x] == 0u && probability[x] > value )
					{
						value = probability[x];
						winner = x;
					}
				taken[winner] = 1u;
				chosen[k] = winner;
				picked += value / total;
			}
			for ( k = 0u; k < TOP; k++ )
			{
				const double weight = probability[chosen[k]] / total / picked * sc[chosen[k]];
				Observe(check,e[row * TOP + k] == chosen[k] ? 0.0 : 1.0,0.0,0.0);
				Observe(check,wt[row * TOP + k],weight,(TOP + EXPERTS + 2.0 * FUNCTION_ERROR / UNIT_F32 + 8.0) * UNIT_F32 * fabs(weight));
			}
		}
	}
	snprintf(shape,sizeof(shape),"rows %u, 128 experts, top 8",rows);
	Report("route_topk",shape,&clean,&corrupted,"experts exact; weights (k + E + 2*16 + 8) eps32 relative");
	for ( row = 0u; row < rows; row++ )
		for ( k = 0u; k < TOP; k++ )
			e[row * TOP + k] = (uint32_t)((row * 37u + (TOP - k) * 13u) % EXPERTS);
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted;
		const uint64_t poke = ((uint64_t)(rows - 1u) * TOP + 3u) * WIDTH + 99u;
		const uint16_t saved = eo[poke];
		memset(check,0,sizeof(*check));
		if ( pass == 1u )
			eo[poke] = ToBf16(Bf16(saved) + 5.0f);
		if ( !Run(SparkOpsRouteCombine(&ops,queue,Whole(&outputs),Whole(&combined),&params),"route_combine") )
			break;
		eo[poke] = saved;
		for ( row = 0u; row < rows; row++ )
			for ( i = 0u; i < WIDTH; i++ )
			{
				float total = 0.0f;
				double magnitude = 0.0;
				for ( k = 0u; k < TOP; k++ )
				{
					total += (float)Bf16(eo[((uint64_t)row * TOP + k) * WIDTH + i]);
					magnitude += fabs(Bf16(eo[((uint64_t)row * TOP + k) * WIDTH + i]));
				}
				Observe(check,Bf16(co[(uint64_t)row * WIDTH + i]),RoundBf16((double)total),UNIT_BF16 * 1e-3 * magnitude);
			}
	}
	snprintf(shape,sizeof(shape),"rows %u, top 8 x 2816 in route order",rows);
	Report("route_combine",shape,&clean,&corrupted,"exact: the fp32 sum of the routes' bf16 outputs in route order, rounded once to bf16");
	SparkDeviceFree(&logits);
	SparkDeviceFree(&scale);
	SparkDeviceFree(&experts);
	SparkDeviceFree(&weights);
	SparkDeviceFree(&outputs);
	SparkDeviceFree(&combined);
}

static void TestLinearRouted(uint32_t rows)
{
	enum { K = 2816u, N = 704u, EXPERTS = 16u, TOP = 8u };
	const uint32_t routes = rows * TOP;
	SparkDeviceBuffer x, w, y, experts, single;
	uint16_t *xv = (uint16_t *)Shared(&x,(uint64_t)rows * K * sizeof(uint16_t),"routed x");
	uint16_t *wv = (uint16_t *)Shared(&w,(uint64_t)EXPERTS * N * K * sizeof(uint16_t),"routed w");
	uint16_t *yv = (uint16_t *)Shared(&y,(uint64_t)routes * N * sizeof(uint16_t),"routed y");
	uint32_t *ev = (uint32_t *)Shared(&experts,routes * sizeof(uint32_t),"routed experts");
	uint16_t *sv = (uint16_t *)Shared(&single,(uint64_t)N * sizeof(uint16_t),"routed single");
	SparkGemvParams params, alone;
	Check clean, corrupted;
	char shape[64];
	uint32_t pass, route, n;
	FillBf16(xv,(uint64_t)rows * K,1.0);
	FillBf16(wv,(uint64_t)EXPERTS * N * K,1.0 / sqrt((double)K));
	for ( route = 0u; route < routes; route++ )
		ev[route] = (route * 7u + 3u) % EXPERTS;
	memset(&params,0,sizeof(params));
	params.rows = routes;
	params.input_dimension = K;
	params.output_dimension = N;
	params.input_stride = K;
	params.output_stride = N;
	params.route_divisor = TOP;
	memset(&clean,0,sizeof(clean));
	memset(&corrupted,0,sizeof(corrupted));
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted;
		const uint32_t victim = routes - 1u;
		if ( pass == 1u )
			ev[victim] = (ev[victim] + 1u) % EXPERTS;
		if ( !Run(SparkOpsLinearRouted(&ops,queue,Whole(&x),Whole(&w),Whole(&y),Whole(&experts),EXPERTS,&params),"linear_routed") )
			break;
		if ( pass == 1u )
			ev[victim] = (ev[victim] + EXPERTS - 1u) % EXPERTS;
		for ( route = 0u; route < routes; route++ )
		{
			alone = params;
			alone.rows = 1u;
			alone.route_divisor = 0u;
			if ( !Run(SparkOpsLinear(&ops,queue,SparkTensorSlice(Whole(&x),(uint64_t)(route / TOP) * K * sizeof(uint16_t),K * sizeof(uint16_t)),
				SparkTensorSlice(Whole(&w),(uint64_t)ev[route] * N * K * sizeof(uint16_t),(uint64_t)N * K * sizeof(uint16_t)),Whole(&single),&alone),
				"linear for one expert") )
				break;
			for ( n = 0u; n < N; n++ )
				Observe(check,yv[(uint64_t)route * N + n] == sv[n] ? 0.0 : 1.0,0.0,0.0);
		}
	}
	snprintf(shape,sizeof(shape),"rows %u x top 8, K 2816 -> N 704, 16 experts",rows);
	Report("linear_routed",shape,&clean,&corrupted,"exact: each route's bits equal the one-row GEMV of its expert");
	SparkDeviceFree(&x);
	SparkDeviceFree(&w);
	SparkDeviceFree(&y);
	SparkDeviceFree(&experts);
	SparkDeviceFree(&single);
}

static void TestTpPartialsF32(uint32_t rows)
{
	enum { K = 2816u, N = 704u, EXPERTS = 16u, TOP = 8u };
	const uint32_t routes = rows * TOP;
	SparkDeviceBuffer x, w, y, experts, single, weights, shared, combined;
	uint16_t *xv = (uint16_t *)Shared(&x,(uint64_t)rows * K * sizeof(uint16_t),"f32 routed x");
	uint16_t *wv = (uint16_t *)Shared(&w,(uint64_t)EXPERTS * N * K * sizeof(uint16_t),"f32 routed w");
	float *yv = (float *)Shared(&y,(uint64_t)routes * N * sizeof(float),"f32 routed y");
	uint32_t *ev = (uint32_t *)Shared(&experts,routes * sizeof(uint32_t),"f32 routed experts");
	float *sv = (float *)Shared(&single,(uint64_t)N * sizeof(float),"f32 routed single");
	float *rv = (float *)Shared(&weights,routes * sizeof(float),"f32 route weights");
	float *hv = (float *)Shared(&shared,(uint64_t)rows * N * sizeof(float),"f32 shared");
	float *cv = (float *)Shared(&combined,(uint64_t)rows * N * sizeof(float),"f32 combined");
	SparkGemvParams params, alone;
	SparkRouteParams route;
	Check clean, corrupted;
	char shape[64];
	uint32_t pass, row, n, k;
	FillBf16(xv,(uint64_t)rows * K,1.0);
	FillBf16(wv,(uint64_t)EXPERTS * N * K,1.0 / sqrt((double)K));
	for ( n = 0u; n < routes; n++ )
	{
		ev[n] = n % 5u == 2u ? SPARK_ROUTE_SKIP : (n * 7u + 3u) % EXPERTS;
		rv[n] = (float)fabs(Normal()) / (float)TOP;
	}
	for ( n = 0u; n < rows * N; n++ )
		hv[n] = (float)Normal();
	memset(&params,0,sizeof(params));
	params.rows = routes;
	params.input_dimension = K;
	params.output_dimension = N;
	params.input_stride = K;
	params.output_stride = N;
	params.route_divisor = TOP;
	params.output_f32 = 1u;
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted;
		const uint32_t victim = routes - 1u;
		memset(check,0,sizeof(*check));
		if ( pass == 1u )
			ev[victim] = (ev[victim] + 1u) % EXPERTS;
		if ( !Run(SparkOpsLinearRouted(&ops,queue,Whole(&x),Whole(&w),Whole(&y),Whole(&experts),EXPERTS,&params),"linear_routed f32") )
			break;
		if ( pass == 1u )
			ev[victim] = (ev[victim] + EXPERTS - 1u) % EXPERTS;
		for ( n = 0u; n < routes; n++ )
		{
			if ( ev[n] == SPARK_ROUTE_SKIP )
			{
				for ( k = 0u; k < N; k++ )
					Observe(check,yv[(uint64_t)n * N + k] == 0.0f ? 0.0 : 1.0,0.0,0.0);
				continue;
			}
			alone = params;
			alone.rows = 1u;
			alone.route_divisor = 0u;
			if ( !Run(SparkOpsLinear(&ops,queue,SparkTensorSlice(Whole(&x),(uint64_t)(n / TOP) * K * sizeof(uint16_t),K * sizeof(uint16_t)),
				SparkTensorSlice(Whole(&w),(uint64_t)ev[n] * N * K * sizeof(uint16_t),(uint64_t)N * K * sizeof(uint16_t)),Whole(&single),&alone),
				"f32 linear for one expert") )
				break;
			for ( k = 0u; k < N; k++ )
				Observe(check,yv[(uint64_t)n * N + k] == sv[k] ? 0.0 : 1.0,0.0,0.0);
		}
	}
	snprintf(shape,sizeof(shape),"rows %u x top 8, K 2816 -> N 704, every 5th route skipped",rows);
	Report("linear_routed_f32",shape,&clean,&corrupted,"exact: each route's f32 output equals the one-row f32 GEMV of its expert, a skipped route +0");
	memset(&route,0,sizeof(route));
	route.rows = rows;
	route.top_k = TOP;
	route.width = N;
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted;
		const float saved = hv[(uint64_t)rows * N - 1u];
		memset(check,0,sizeof(*check));
		if ( pass == 1u )
			hv[(uint64_t)rows * N - 1u] = saved + 1.0f;
		if ( !Run(SparkOpsRouteCombineWeightedSharedF32(&ops,queue,Whole(&y),Whole(&weights),Whole(&shared),Whole(&combined),&route),
			"route_combine_weighted_shared_f32") )
			break;
		hv[(uint64_t)rows * N - 1u] = saved;
		for ( row = 0u; row < rows; row++ )
			for ( n = 0u; n < N; n++ )
			{
				float total = 0.0f;
				for ( k = 0u; k < TOP; k++ )
					total = fmaf(yv[((uint64_t)row * TOP + k) * N + n],rv[row * TOP + k],total);
				total += hv[(uint64_t)row * N + n];
				Observe(check,cv[(uint64_t)row * N + n] == total ? 0.0 : 1.0,0.0,0.0);
			}
	}
	snprintf(shape,sizeof(shape),"rows %u x top 8, width 704",rows);
	Report("route_combine_weighted_shared_f32",shape,&clean,&corrupted,"exact: an FP32 FMA chain in route order plus the f32 shared expert, unrounded");
	SparkDeviceFree(&x);
	SparkDeviceFree(&w);
	SparkDeviceFree(&y);
	SparkDeviceFree(&experts);
	SparkDeviceFree(&single);
	SparkDeviceFree(&weights);
	SparkDeviceFree(&shared);
	SparkDeviceFree(&combined);
}

static void TestLinearRoutedSkip(uint32_t rows)
{
	enum { K = 2816u, N = 704u, EXPERTS = 16u, TOP = 8u };
	const uint32_t routes = rows * TOP;
	SparkDeviceBuffer x, w, y, experts, single;
	uint16_t *xv = (uint16_t *)Shared(&x,(uint64_t)rows * K * sizeof(uint16_t),"skip x");
	uint16_t *wv = (uint16_t *)Shared(&w,(uint64_t)EXPERTS * N * K * sizeof(uint16_t),"skip w");
	uint16_t *yv = (uint16_t *)Shared(&y,(uint64_t)routes * N * sizeof(uint16_t),"skip y");
	uint32_t *ev = (uint32_t *)Shared(&experts,routes * sizeof(uint32_t),"skip experts");
	uint16_t *sv = (uint16_t *)Shared(&single,(uint64_t)N * sizeof(uint16_t),"skip single");
	SparkGemvParams params, alone;
	Check clean, corrupted;
	char shape[64];
	uint32_t pass, route, n;
	FillBf16(xv,(uint64_t)rows * K,1.0);
	FillBf16(wv,(uint64_t)EXPERTS * N * K,1.0 / sqrt((double)K));
	for ( route = 0u; route < routes; route++ )
		ev[route] = route % 3u == 1u ? SPARK_ROUTE_SKIP : (route * 7u + 3u) % EXPERTS;
	memset(&params,0,sizeof(params));
	params.rows = routes;
	params.input_dimension = K;
	params.output_dimension = N;
	params.input_stride = K;
	params.output_stride = N;
	params.route_divisor = TOP;
	memset(&clean,0,sizeof(clean));
	memset(&corrupted,0,sizeof(corrupted));
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted;
		FillBf16(yv,(uint64_t)routes * N,1.0);
		if ( pass == 1u )
			ev[1] = 5u;
		if ( !Run(SparkOpsLinearRouted(&ops,queue,Whole(&x),Whole(&w),Whole(&y),Whole(&experts),EXPERTS,&params),"linear_routed skip") )
			break;
		if ( pass == 1u )
			ev[1] = SPARK_ROUTE_SKIP;
		for ( route = 0u; route < routes; route++ )
		{
			if ( ev[route] == SPARK_ROUTE_SKIP )
			{
				for ( n = 0u; n < N; n++ )
					Observe(check,yv[(uint64_t)route * N + n] == 0u ? 0.0 : 1.0,0.0,0.0);
				continue;
			}
			alone = params;
			alone.rows = 1u;
			alone.route_divisor = 0u;
			if ( !Run(SparkOpsLinear(&ops,queue,SparkTensorSlice(Whole(&x),(uint64_t)(route / TOP) * K * sizeof(uint16_t),K * sizeof(uint16_t)),
				SparkTensorSlice(Whole(&w),(uint64_t)ev[route] * N * K * sizeof(uint16_t),(uint64_t)N * K * sizeof(uint16_t)),Whole(&single),&alone),
				"linear for one expert") )
				break;
			for ( n = 0u; n < N; n++ )
				Observe(check,yv[(uint64_t)route * N + n] == sv[n] ? 0.0 : 1.0,0.0,0.0);
		}
	}
	snprintf(shape,sizeof(shape),"rows %u x top 8, every third route skipped",rows);
	Report("linear_routed_skip",shape,&clean,&corrupted,"exact: a skipped route writes +0 rows, the others equal their expert's one-row GEMV");
	SparkDeviceFree(&x);
	SparkDeviceFree(&w);
	SparkDeviceFree(&y);
	SparkDeviceFree(&experts);
	SparkDeviceFree(&single);
}

static void TestHeadGate(uint32_t rows, uint32_t heads, uint32_t activation)
{
	enum { DIM = 128u };
	const uint32_t stride = heads + (heads & 1u);
	SparkDeviceBuffer values, logits;
	uint16_t *v = (uint16_t *)Shared(&values,(uint64_t)rows * heads * DIM * 2u,"head gate values");
	uint16_t *g = (uint16_t *)Shared(&logits,(uint64_t)rows * stride * 2u,"head gate logits");
	uint16_t *original = (uint16_t *)malloc((size_t)rows * heads * DIM * 2u);
	SparkHeadGateParams params;
	Check clean, corrupted;
	char shape[64];
	uint32_t pass, row, head, i;
	FillBf16(original,(uint64_t)rows * heads * DIM,2.0);
	for ( i = 0u; i < rows * stride; i++ )
		g[i] = ToBf16((float)(Normal() * 8.0));
	g[0] = ToBf16(25.0f);
	g[1] = ToBf16(-30.0f);
	memset(&params,0,sizeof(params));
	params.rows = rows;
	params.heads = heads;
	params.head_dimension = DIM;
	params.gate_stride = stride;
	params.activation = activation;
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted;
		const uint16_t saved = g[(rows - 1u) * stride + heads - 1u];
		memset(check,0,sizeof(*check));
		memcpy(v,original,(size_t)rows * heads * DIM * 2u);
		if ( pass == 1u )
			g[(rows - 1u) * stride + heads - 1u] = ToBf16(Bf16(saved) + 4.0f);
		if ( !Run(SparkOpsHeadGate(&ops,queue,Whole(&values),Whole(&logits),&params),"head_gate") )
			break;
		g[(rows - 1u) * stride + heads - 1u] = saved;
		for ( row = 0u; row < rows; row++ )
			for ( head = 0u; head < heads; head++ )
			{
				const float logit = Bf16(g[row * stride + head]);
				const double raw = activation == SPARK_HEAD_GATE_SIGMOID_BF16 ? Sigmoid(logit) : (logit > 20.0f ? logit : log1p(exp((double)logit)));
				const double gate = RoundBf16(raw), gate_slack = FlipSlack(raw,4.0 * FUNCTION_ERROR);
				for ( i = 0u; i < DIM; i++ )
				{
					const uint64_t at = ((uint64_t)row * heads + head) * DIM + i;
					const double expected = RoundBf16(Bf16(original[at]) * gate);
					Observe(check,Bf16(v[at]),expected,fabs(expected) * UNIT_BF16 + fabs(Bf16(original[at])) * gate_slack * (1.0 + UNIT_BF16) + 1e-30);
				}
			}
	}
	snprintf(shape,sizeof(shape),"rows %u, %u heads x 128",rows,heads);
	Report(activation == SPARK_HEAD_GATE_SIGMOID_BF16 ? "head_gate_sigmoid" : "head_gate_softplus",shape,&clean,&corrupted,
		"bf16(v bf16(gate)), gate softplus (log1p(exp), Metal's log1p emulated) or sigmoid: u|y| + |v| flip slack of the gate within 4*16 eps32");
	free(original);
	SparkDeviceFree(&values);
	SparkDeviceFree(&logits);
}

static void TestHeadGateBiased(uint32_t rows, uint32_t heads, uint32_t activation)
{
	enum { DIM = 128u };
	const uint32_t stride = heads * DIM;
	SparkDeviceBuffer values, logits, bias;
	uint16_t *v = (uint16_t *)Shared(&values,(uint64_t)rows * heads * DIM * 2u,"biased gate values");
	uint16_t *g = (uint16_t *)Shared(&logits,(uint64_t)rows * stride * 2u,"biased gate logits");
	float *b = (float *)Shared(&bias,(uint64_t)heads * 4u,"biased gate bias");
	uint16_t *original = (uint16_t *)malloc((size_t)rows * heads * DIM * 2u);
	SparkHeadGateParams params;
	Check clean, corrupted;
	char shape[64];
	uint32_t pass, row, head, i;
	FillBf16(original,(uint64_t)rows * heads * DIM,2.0);
	for ( i = 0u; i < rows * stride; i++ )
		g[i] = ToBf16((float)(Normal() * 4.0));
	for ( head = 0u; head < heads; head++ )
		b[head] = (float)(-1.5 + 0.7 * (double)head);
	memset(&params,0,sizeof(params));
	params.rows = rows;
	params.heads = heads;
	params.head_dimension = DIM;
	params.gate_stride = stride;
	params.gate_head_stride = DIM;
	params.activation = activation;
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted;
		const float saved = b[heads - 1u];
		memset(check,0,sizeof(*check));
		memcpy(v,original,(size_t)rows * heads * DIM * 2u);
		if ( pass == 1u )
			b[heads - 1u] = saved + 5.0f;
		{
			SparkTensor bt = Whole(&bias);
			if ( !Run(SparkOpsHeadGateBiased(&ops,queue,Whole(&values),Whole(&logits),&bt,&params),"head_gate_biased") )
				break;
		}
		b[heads - 1u] = saved;
		for ( row = 0u; row < rows; row++ )
			for ( head = 0u; head < heads; head++ )
				for ( i = 0u; i < DIM; i++ )
				{
					const uint64_t at = ((uint64_t)row * heads + head) * DIM + i;
					const double shifted = RoundBf16((double)Bf16(g[at]) + (double)b[head]);
					const double raw = Sigmoid(shifted);
					const double gate = activation == SPARK_HEAD_GATE_SIGMOID_BF16 ? RoundBf16(raw) : raw;
					const double gate_slack = activation == SPARK_HEAD_GATE_SIGMOID_BF16 ? FlipSlack(raw,4.0 * FUNCTION_ERROR) : 4.0 * FUNCTION_ERROR * raw;
					const double expected = RoundBf16(Bf16(original[at]) * gate);
					Observe(check,Bf16(v[at]),expected,fabs(expected) * UNIT_BF16 + fabs(Bf16(original[at])) * gate_slack * (1.0 + UNIT_BF16) + 1e-30);
				}
	}
	snprintf(shape,sizeof(shape),"rows %u, %u heads x 128, bias",rows,heads);
	Report(activation == SPARK_HEAD_GATE_SIGMOID_BF16 ? "head_gate_biased_bf16" : "head_gate_biased",shape,&clean,&corrupted,
		"bf16(v sigmoid(bf16(g + b[h]))) per element: u|y| + |v| gate slack");
	free(original);
	SparkDeviceFree(&values);
	SparkDeviceFree(&logits);
	SparkDeviceFree(&bias);
}

static void TestHeadGateElements(uint32_t rows, uint32_t heads, uint32_t self)
{
	enum { DIM = 128u, HEAD_STRIDE = 320u, OFFSET = 192u };
	const uint32_t dim = self != 0u ? 16u : DIM, stride = self != 0u ? dim : heads * HEAD_STRIDE;
	SparkDeviceBuffer values, logits;
	uint16_t *v = (uint16_t *)Shared(&values,(uint64_t)rows * heads * dim * 2u,"element gate values");
	uint16_t *g = self != 0u ? v : (uint16_t *)Shared(&logits,(uint64_t)rows * stride * 2u,"element gate logits");
	uint16_t *original = (uint16_t *)malloc((size_t)rows * heads * dim * 2u);
	uint16_t *gates = (uint16_t *)malloc((size_t)rows * stride * 2u);
	SparkHeadGateParams params;
	Check clean, corrupted;
	char shape[80];
	uint32_t pass, row, head, i;
	FillBf16(original,(uint64_t)rows * heads * dim,2.0);
	if ( self == 0u )
		for ( i = 0u; i < rows * stride; i++ )
			g[i] = ToBf16((float)(Normal() * 6.0));
	memset(&params,0,sizeof(params));
	params.rows = rows;
	params.heads = heads;
	params.head_dimension = dim;
	params.gate_stride = stride;
	params.gate_head_stride = self != 0u ? dim : HEAD_STRIDE;
	params.gate_offset = self != 0u ? 0u : OFFSET;
	params.activation = SPARK_HEAD_GATE_SIGMOID;
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted;
		const uint64_t poke = self != 0u ? (uint64_t)(rows - 1u) * dim + 5u : (uint64_t)(rows - 1u) * stride + (heads - 1u) * HEAD_STRIDE + OFFSET + 7u;
		memset(check,0,sizeof(*check));
		memcpy(v,original,(size_t)rows * heads * dim * 2u);
		memcpy(gates,g,(size_t)rows * stride * 2u);
		if ( pass == 1u )
			g[poke] = ToBf16(Bf16(g[poke]) + (self != 0u ? 6.0f : -9.0f));
		if ( !Run(SparkOpsHeadGate(&ops,queue,Whole(&values),self != 0u ? Whole(&values) : Whole(&logits),&params),"head_gate elements") )
			break;
		if ( self == 0u )
			memcpy(g,gates,(size_t)rows * stride * 2u);
		for ( row = 0u; row < rows; row++ )
			for ( head = 0u; head < heads; head++ )
				for ( i = 0u; i < dim; i++ )
				{
					const uint64_t at = ((uint64_t)row * heads + head) * dim + i;
					const double x = Bf16(original[at]);
					const double logit = self != 0u ? x : Bf16(gates[(uint64_t)row * stride + head * HEAD_STRIDE + OFFSET + i]);
					const double expected = x * Sigmoid(logit);
					Observe(check,Bf16(v[at]),expected,fabs(expected) * (UNIT_BF16 + 4.0 * FUNCTION_ERROR) + 1e-30);
				}
	}
	snprintf(shape,sizeof(shape),self != 0u ? "rows %u, %u x 16, gated by itself" : "rows %u, %u heads x 128 from query rows (stride 320, offset 192)",rows,heads);
	Report("head_gate_sigmoid_elements",shape,&clean,&corrupted,"bf16(v sigmoid(g)) per element, the sigmoid unrounded: u|y| + 4*16 eps32 |y|");
	free(original);
	free(gates);
	SparkDeviceFree(&values);
	if ( self == 0u )
		SparkDeviceFree(&logits);
}

static void TestRouteLocal(void)
{
	enum { ROWS = 37u, TOP = 8u, EXPERTS = 128u, FIRST = 48u, LOCAL = 16u };
	SparkDeviceBuffer experts;
	uint32_t *ev = (uint32_t *)Shared(&experts,ROWS * TOP * sizeof(uint32_t),"local experts");
	uint32_t original[ROWS * TOP];
	SparkRouteParams params;
	Check clean, corrupted;
	uint32_t pass, i;
	for ( i = 0u; i < ROWS * TOP; i++ )
		original[i] = (uint32_t)(NextRandom() % EXPERTS);
	original[0] = FIRST;
	original[1] = FIRST + LOCAL - 1u;
	original[2] = FIRST + LOCAL;
	original[3] = FIRST - 1u;
	memset(&params,0,sizeof(params));
	params.rows = ROWS;
	params.experts = EXPERTS;
	params.top_k = TOP;
	params.first_expert = FIRST;
	params.local_experts = LOCAL;
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted;
		memset(check,0,sizeof(*check));
		memcpy(ev,original,sizeof(original));
		if ( pass == 1u )
			ev[0] = FIRST + 1u;
		if ( !Run(SparkOpsRouteLocal(&ops,queue,Whole(&experts),&params),"route_local") )
			break;
		for ( i = 0u; i < ROWS * TOP; i++ )
		{
			const uint32_t expected = original[i] - FIRST < LOCAL ? original[i] - FIRST : SPARK_ROUTE_SKIP;
			Observe(check,ev[i] == expected ? 0.0 : 1.0,0.0,0.0);
		}
	}
	Report("route_local","rows 37 x top 8, experts 48..63 of 128",&clean,&corrupted,"exact: local experts renumbered from 0, the rest skipped");
	SparkDeviceFree(&experts);
}

static void TestGatherSlice(void)
{
	enum { SLICE = 512u, RANKS = 8u, RANK = 3u, WIDTH = 2816u, ROWS = 24u };
	SparkDeviceBuffer table, ids, out;
	uint16_t *t = (uint16_t *)Shared(&table,(uint64_t)SLICE * WIDTH * 2u,"slice table");
	uint32_t *id = (uint32_t *)Shared(&ids,ROWS * 4u,"slice ids");
	uint16_t *o = (uint16_t *)Shared(&out,(uint64_t)ROWS * WIDTH * 2u,"slice out");
	Check clean, corrupted;
	uint32_t pass, row, i, error = 0u;
	FillBf16(t,(uint64_t)SLICE * WIDTH,1.0);
	for ( row = 0u; row < ROWS; row++ )
		id[row] = row % 2u == 0u ? RANK * SLICE + (uint32_t)(NextRandom() % SLICE) : (uint32_t)(NextRandom() % (SLICE * RANKS));
	id[1] = RANK * SLICE - 1u;
	id[3] = (RANK + 1u) * SLICE;
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted;
		const uint64_t victim = (uint64_t)(id[0] - RANK * SLICE) * WIDTH + 9u;
		const uint16_t saved = t[victim];
		memset(check,0,sizeof(*check));
		FillBf16(o,(uint64_t)ROWS * WIDTH,1.0);
		if ( pass == 1u )
			t[victim] = ToBf16(Bf16(saved) + 1.0f);
		if ( !Run(SparkOpsGatherSlice(&ops,queue,Whole(&table),Whole(&ids),Whole(&out),ROWS,WIDTH,SLICE,RANK * SLICE),"gather_slice") )
			break;
		t[victim] = saved;
		for ( row = 0u; row < ROWS; row++ )
			for ( i = 0u; i < WIDTH; i++ )
			{
				const uint32_t local = id[row] - RANK * SLICE;
				Observe(check,o[(uint64_t)row * WIDTH + i] == (local < SLICE ? t[(uint64_t)local * WIDTH + i] : 0u) ? 0.0 : 1.0,0.0,0.0);
			}
	}
	if ( SparkDeviceOpsTakeError(&ops,&error) != SPARK_STATUS_OK )
	{
		printf("FAIL gather_slice: a sliced gather raised the device error word (row %u)\n",error - 1u);
		failures++;
	}
	Report("gather_slice","rows 24, width 2816, rank 3 of 8 holding 512 rows",&clean,&corrupted,
		"exact: rows in the rank's slice are copied, every other row is +0");
	SparkDeviceFree(&table);
	SparkDeviceFree(&ids);
	SparkDeviceFree(&out);
}

static void TestSegmentedMap(void)
{
	enum { WIDTH = 4096u, ROWS = 640u, STRIDE = 1u << 20, GATHERED = 9u };
	const uint64_t bytes = (uint64_t)ROWS * WIDTH * sizeof(uint16_t);
	char path[] = "/tmp/spark_segmented_map_XXXXXX";
	uint16_t *values = (uint16_t *)malloc((size_t)bytes);
	SparkDeviceBuffer mapped, ids, out;
	uint32_t *id = (uint32_t *)Shared(&ids,GATHERED * 4u,"segment ids");
	uint16_t *o = (uint16_t *)Shared(&out,(uint64_t)GATHERED * WIDTH * 2u,"segment out");
	Check clean, corrupted;
	uint32_t pass, row, i, first;
	int fd = mkstemp(path);
	FillBf16(values,(uint64_t)ROWS * WIDTH,1.0);
	if ( fd < 0 || write(fd,values,(size_t)bytes) != (ssize_t)bytes ||
		SparkDeviceMapFileSegments(&mapped,fd,0u,bytes,STRIDE,"segmented file") != SPARK_STATUS_OK )
	{
		printf("FAIL segmented_map: cannot write or map %s in 1 MiB segments\n",path);
		failures++;
		if ( fd >= 0 )
			close(fd);
		unlink(path);
		free(values);
		return;
	}
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted;
		memset(check,0,sizeof(*check));
		for ( first = 0u; first + STRIDE / (WIDTH * 2u) <= ROWS; first += 61u )
		{
			const uint32_t window = STRIDE / (WIDTH * 2u);
			for ( row = 0u; row < GATHERED; row++ )
				id[row] = (row * 13u) % window;
			if ( pass == 1u && first == 61u )
				id[2] = (id[2] + 1u) % window;
			if ( !Run(SparkOpsGather(&ops,queue,SparkTensorAt(&mapped,(uint64_t)first * WIDTH * 2u,(uint64_t)window * WIDTH * 2u),Whole(&ids),Whole(&out),
				GATHERED,WIDTH,window),"segmented gather") )
				break;
			if ( pass == 1u && first == 61u )
				id[2] = (id[2] + window - 1u) % window;
			for ( row = 0u; row < GATHERED; row++ )
				for ( i = 0u; i < WIDTH; i++ )
					Observe(check,o[(uint64_t)row * WIDTH + i] == values[(uint64_t)(first + id[row]) * WIDTH + i] ? 0.0 : 1.0,0.0,0.0);
		}
	}
	Report("segmented_map","640 rows of 8 KiB in 1 MiB segments, windows of 1 MiB at every 61st row",&clean,&corrupted,
		"exact: a tensor read through its segment equals the file bytes");
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted;
		const uint32_t window = (2u * STRIDE + 16384u) / (WIDTH * 2u);
		const uint64_t start = (uint64_t)STRIDE - 8192u;
		memset(check,0,sizeof(*check));
		for ( row = 0u; row < GATHERED; row++ )
			id[row] = (row * 71u) % window;
		if ( pass == 1u )
			id[4] = (id[4] + 1u) % window;
		if ( !Run(SparkOpsGather(&ops,queue,SparkTensorAt(&mapped,start,(uint64_t)window * WIDTH * 2u),Whole(&ids),Whole(&out),GATHERED,WIDTH,window),
			"wide segmented gather") )
			break;
		if ( pass == 1u )
			id[4] = (id[4] + window - 1u) % window;
		for ( row = 0u; row < GATHERED; row++ )
			for ( i = 0u; i < WIDTH; i++ )
				Observe(check,o[(uint64_t)row * WIDTH + i] == values[start / 2u + (uint64_t)id[row] * WIDTH + i] ? 0.0 : 1.0,0.0,0.0);
	}
	Report("segmented_map","a binding of two strides and 16 KiB that starts 8 KiB before a stride boundary",&clean,&corrupted,
		"exact: a binding wider than a stride reads the file bytes across both boundaries");
	if ( SparkDeviceSegmented(SparkTensorAt(&mapped,0u,8192u).range) != 1u || SparkDeviceSegmented(Whole(&ids).range) != 0u )
	{
		printf("FAIL segmented_map: the segmented query does not tell the mapped file from a shared buffer\n");
		failures++;
	}
	else
		printf("PASS segmented_map          the segmented query names the mapped file and not a shared buffer\n");
	SparkDeviceFree(&mapped);
	SparkDeviceFree(&ids);
	SparkDeviceFree(&out);
	close(fd);
	unlink(path);
	free(values);
}

static void TestRankKernels(uint32_t ranks, uint32_t rows, uint32_t width)
{
	const uint64_t elements = (uint64_t)rows * width;
	SparkDeviceBuffer lanes, full, wide, wide_full, ordered;
	uint16_t *lv = (uint16_t *)Shared(&lanes,(uint64_t)ranks * elements * 2u,"rank lanes");
	uint16_t *fv = (uint16_t *)Shared(&full,elements * 2u,"rank sum");
	uint64_t *wv = (uint64_t *)Shared(&wide,(uint64_t)ranks * rows * 8u,"rank max lanes");
	uint64_t *mv = (uint64_t *)Shared(&wide_full,(uint64_t)rows * 8u,"rank max");
	uint16_t *ov = (uint16_t *)Shared(&ordered,(uint64_t)ranks * elements * 2u,"rank rows");
	Check clean, corrupted;
	char shape[96];
	uint64_t i;
	uint32_t pass, rank, row, column;
	for ( i = 0u; i < (uint64_t)ranks * elements; i++ )
		lv[i] = ToBf16((float)ldexp(Normal(),(int)(NextRandom() % 24u) - 12));
	for ( i = 0u; i < (uint64_t)ranks * rows; i++ )
		wv[i] = NextRandom();
	snprintf(shape,sizeof(shape),"%u ranks, rows %u, width %u",ranks,rows,width);
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted;
		const uint64_t victim = (uint64_t)(ranks - 1u) * elements + 5u;
		const uint16_t saved = lv[victim];
		memset(check,0,sizeof(*check));
		if ( pass == 1u )
			lv[victim] = ToBf16(Bf16(saved) + 64.0f);
		if ( !Run(SparkOpsRankSumBf16(&ops,queue,Whole(&lanes),Whole(&full),ranks,elements),"rank_sum_bf16") )
			break;
		lv[victim] = saved;
		for ( i = 0u; i < elements; i++ )
		{
			float total = 0.0f;
			for ( rank = 0u; rank < ranks; rank++ )
				total += Bf16(lv[(uint64_t)rank * elements + i]);
			Observe(check,fv[i] == ToBf16(total) ? 0.0 : 1.0,0.0,0.0);
		}
	}
	Report("rank_sum_bf16",shape,&clean,&corrupted,"exact: an f32 sum from +0 over ranks 0..N-1 and one rounding to bf16, CUDA's all-reduce order");
	{
		SparkDeviceBuffer wide_lanes;
		float *flv = (float *)Shared(&wide_lanes,(uint64_t)ranks * elements * sizeof(float),"rank f32 lanes");
		for ( i = 0u; i < (uint64_t)ranks * elements; i++ )
			flv[i] = (float)ldexp(Normal(),(int)(NextRandom() % 24u) - 12);
		for ( pass = 0u; pass < 2u; pass++ )
		{
			Check *check = pass == 0u ? &clean : &corrupted;
			const uint64_t victim = (uint64_t)(ranks - 1u) * elements + 5u;
			const float saved = flv[victim];
			memset(check,0,sizeof(*check));
			if ( pass == 1u )
				flv[victim] = saved + 64.0f;
			if ( !Run(SparkOpsRankSumF32(&ops,queue,Whole(&wide_lanes),Whole(&full),ranks,elements),"rank_sum_f32") )
				break;
			flv[victim] = saved;
			for ( i = 0u; i < elements; i++ )
			{
				float total = 0.0f;
				for ( rank = 0u; rank < ranks; rank++ )
					total += flv[(uint64_t)rank * elements + i];
				Observe(check,fv[i] == ToBf16(total) ? 0.0 : 1.0,0.0,0.0);
			}
		}
		Report("rank_sum_f32",shape,&clean,&corrupted,"exact: an f32 sum of the ranks' f32 partials from +0 over ranks 0..N-1 and one rounding to bf16");
		SparkDeviceFree(&wide_lanes);
	}
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted;
		const uint64_t saved = wv[(uint64_t)(ranks - 1u) * rows];
		memset(check,0,sizeof(*check));
		if ( pass == 1u )
			wv[(uint64_t)(ranks - 1u) * rows] = UINT64_MAX;
		if ( !Run(SparkOpsRankMaxU64(&ops,queue,Whole(&wide),Whole(&wide_full),ranks,rows),"rank_max_u64") )
			break;
		wv[(uint64_t)(ranks - 1u) * rows] = saved;
		for ( row = 0u; row < rows; row++ )
		{
			uint64_t best = 0u;
			for ( rank = 0u; rank < ranks; rank++ )
				best = wv[(uint64_t)rank * rows + row] > best ? wv[(uint64_t)rank * rows + row] : best;
			Observe(check,mv[row] == best ? 0.0 : 1.0,0.0,0.0);
		}
	}
	Report("rank_max_u64",shape,&clean,&corrupted,"exact: the largest packed (score, token) word of every rank");
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted;
		const uint16_t saved = lv[elements + 3u];
		memset(check,0,sizeof(*check));
		if ( pass == 1u )
			lv[elements + 3u] = (uint16_t)(saved ^ 0x0100u);
		if ( !Run(SparkOpsRankRows(&ops,queue,Whole(&lanes),Whole(&ordered),ranks,rows,width),"rank_rows") )
			break;
		lv[elements + 3u] = saved;
		for ( row = 0u; row < rows; row++ )
			for ( rank = 0u; rank < ranks; rank++ )
				for ( column = 0u; column < width; column++ )
					Observe(check,ov[((uint64_t)row * ranks + rank) * width + column] == lv[((uint64_t)rank * rows + row) * width + column] ? 0.0 : 1.0,0.0,0.0);
	}
	Report("rank_rows",shape,&clean,&corrupted,"exact: rank-major gathered rows become rows of every rank's columns in rank order");
	SparkDeviceFree(&lanes);
	SparkDeviceFree(&full);
	SparkDeviceFree(&wide);
	SparkDeviceFree(&wide_full);
	SparkDeviceFree(&ordered);
}

static double E2m1(uint32_t nibble)
{
	static const double magnitude[8] = { 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0 };
	return((nibble & 8u) != 0u ? -magnitude[nibble & 7u] : magnitude[nibble & 7u]);
}

static void TestLinearRoutedMxfp4(uint32_t rows, uint32_t K, uint32_t N)
{
	enum { EXPERTS = 16u, TOP = 8u };
	const uint32_t routes = rows * TOP, groups = K / SPARK_MXFP4_GROUP;
	SparkDeviceBuffer x, w, scale, y, experts;
	uint16_t *xv = (uint16_t *)Shared(&x,(uint64_t)rows * K * sizeof(uint16_t),"mxfp4 routed x");
	uint8_t *wv = (uint8_t *)Shared(&w,(uint64_t)EXPERTS * N * (K / 2u),"mxfp4 routed w");
	uint8_t *sv = (uint8_t *)Shared(&scale,(uint64_t)EXPERTS * N * groups,"mxfp4 routed scale");
	uint16_t *yv = (uint16_t *)Shared(&y,(uint64_t)routes * N * sizeof(uint16_t),"mxfp4 routed y");
	uint32_t *ev = (uint32_t *)Shared(&experts,routes * sizeof(uint32_t),"mxfp4 routed experts");
	SparkGemvParams params;
	Check clean, corrupted;
	char shape[80];
	uint64_t index;
	uint32_t pass, route, n, k;
	FillBf16(xv,(uint64_t)rows * K,1.0);
	for ( index = 0u; index < (uint64_t)EXPERTS * N * (K / 2u); index++ )
		wv[index] = (uint8_t)(NextRandom() & 0xffu);
	for ( index = 0u; index < (uint64_t)EXPERTS * N * groups; index++ )
		sv[index] = (uint8_t)(120u + NextRandom() % 6u);
	for ( route = 0u; route < routes; route++ )
		ev[route] = (route * 7u + 3u) % EXPERTS;
	memset(&params,0,sizeof(params));
	params.rows = routes;
	params.input_dimension = K;
	params.output_dimension = N;
	params.input_stride = K;
	params.output_stride = N;
	params.route_divisor = TOP;
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted;
		const uint32_t victim = routes - 1u;
		memset(check,0,sizeof(*check));
		if ( pass == 1u )
			ev[victim] = (ev[victim] + 1u) % EXPERTS;
		if ( !Run(SparkOpsLinearRoutedMxfp4(&ops,queue,Whole(&x),Whole(&w),Whole(&scale),Whole(&y),Whole(&experts),EXPERTS,&params),"linear_routed_mxfp4") )
			break;
		if ( pass == 1u )
			ev[victim] = (ev[victim] + EXPERTS - 1u) % EXPERTS;
		for ( route = 0u; route < routes; route++ )
			for ( n = 0u; n < N; n++ )
			{
				const uint64_t neuron = (uint64_t)ev[route] * N + n;
				double sum = 0.0, magnitude = 0.0;
				for ( k = 0u; k < K; k++ )
				{
					const uint8_t byte = wv[neuron * (K / 2u) + k / 2u];
					const double weight = E2m1((k % 2u) == 0u ? byte & 15u : byte >> 4u) * ldexp(1.0,(int)sv[neuron * groups + k / SPARK_MXFP4_GROUP] - 127);
					const double term = weight * Bf16(xv[(uint64_t)(route / TOP) * K + k]);
					sum += term;
					magnitude += fabs(term);
				}
				Observe(check,Bf16(yv[(uint64_t)route * N + n]),sum,UNIT_BF16 * fabs(sum) + (1.0 + UNIT_BF16) * Gamma(K + K / SPARK_MXFP4_GROUP + 2u) * magnitude);
			}
	}
	snprintf(shape,sizeof(shape),"rows %u x top 8, K %u -> N %u, 16 experts",rows,K,N);
	Report("linear_routed_mxfp4",shape,&clean,&corrupted,"u|y| + (1+u) gamma_(K + K/32 + 2) sum|x w s|, u = 2^-8");
	SparkDeviceFree(&x);
	SparkDeviceFree(&w);
	SparkDeviceFree(&scale);
	SparkDeviceFree(&y);
	SparkDeviceFree(&experts);
}

static void TestLinearRoutedFp8(uint32_t rows, uint32_t K, uint32_t N, uint32_t mx)
{
	enum { EXPERTS = 16u, TOP = 8u };
	const uint32_t routes = rows * TOP, group = mx != 0u ? SPARK_MXFP8_GROUP : SPARK_FP8_SCALE_K, groups = K / group;
	SparkDeviceBuffer x, w, scale, y, experts;
	uint16_t *xv = (uint16_t *)Shared(&x,(uint64_t)rows * K * sizeof(uint16_t),"fp8 routed x");
	uint8_t *wv = (uint8_t *)Shared(&w,(uint64_t)EXPERTS * N * K,"fp8 routed w");
	void *scale_bytes = Shared(&scale,(uint64_t)EXPERTS * N * groups * (mx != 0u ? 1u : sizeof(float)),"fp8 routed scale");
	uint8_t *sv = (uint8_t *)scale_bytes;
	float *sf = (float *)scale_bytes;
	uint16_t *yv = (uint16_t *)Shared(&y,(uint64_t)routes * N * sizeof(uint16_t),"fp8 routed y");
	uint32_t *ev = (uint32_t *)Shared(&experts,routes * sizeof(uint32_t),"fp8 routed experts");
	const char *name = mx != 0u ? "linear_routed_mxfp8" : "linear_routed_fp8";
	SparkGemvParams params;
	Check clean, corrupted;
	char shape[96];
	uint64_t index;
	uint32_t pass, route, n, k;
	FillBf16(xv,(uint64_t)rows * K,1.0);
	for ( index = 0u; index < (uint64_t)EXPERTS * N * K; index++ )
	{
		const uint8_t code = (uint8_t)(NextRandom() & 0xffu);
		wv[index] = (code & 0x7fu) == 0x7fu ? (uint8_t)(code ^ 1u) : code;
	}
	for ( index = 0u; index < (uint64_t)EXPERTS * N * groups; index++ )
		if ( mx != 0u )
			sv[index] = (uint8_t)(116u + NextRandom() % 4u);
		else
			sf[index] = (float)ldexp(0.75 + 0.5 * Uniform(),-10 - (int)(NextRandom() % 3u));
	for ( route = 0u; route < routes; route++ )
		ev[route] = route == 5u ? SPARK_ROUTE_SKIP : (route * 7u + 3u) % EXPERTS;
	memset(&params,0,sizeof(params));
	params.rows = routes;
	params.input_dimension = K;
	params.output_dimension = N;
	params.input_stride = K;
	params.output_stride = N;
	params.route_divisor = TOP;
	params.scale_group = mx != 0u ? SPARK_MXFP8_GROUP : 0u;
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted;
		const uint32_t victim = routes - 1u;
		memset(check,0,sizeof(*check));
		if ( pass == 1u )
			ev[victim] = (ev[victim] + 1u) % EXPERTS;
		if ( !Run(SparkOpsLinearRoutedFp8(&ops,queue,Whole(&x),Whole(&w),Whole(&scale),Whole(&y),Whole(&experts),EXPERTS,&params),name) )
			break;
		if ( pass == 1u )
			ev[victim] = (ev[victim] + EXPERTS - 1u) % EXPERTS;
		for ( route = 0u; route < routes; route++ )
			for ( n = 0u; n < N; n++ )
			{
				double sum = 0.0, magnitude = 0.0;
				if ( ev[route] != SPARK_ROUTE_SKIP )
					for ( k = 0u; k < K; k++ )
					{
						const uint64_t neuron = (uint64_t)ev[route] * N + n, at = neuron * groups + k / group;
						const double weight = E4m3(wv[neuron * K + k]) * (mx != 0u ? ldexp(1.0,(int)sv[at] - 127) : (double)sf[at]);
						const double term = weight * Bf16(xv[(uint64_t)(route / TOP) * K + k]);
						sum += term;
						magnitude += fabs(term);
					}
				Observe(check,Bf16(yv[(uint64_t)route * N + n]),sum,UNIT_BF16 * fabs(sum) + (1.0 + UNIT_BF16) * Gamma(K + K / SPARK_FP8_CHUNK + 2u) * magnitude);
			}
	}
	snprintf(shape,sizeof(shape),"rows %u x top 8, K %u -> N %u, 16 experts, one skipped route%s",rows,K,N,mx != 0u ? "" : ", f32 scale per 128");
	Report(name,shape,&clean,&corrupted,"u|y| + (1+u) gamma_(K + K/16 + 2) sum|x w s|, u = 2^-8");
	SparkDeviceFree(&x);
	SparkDeviceFree(&w);
	SparkDeviceFree(&scale);
	SparkDeviceFree(&y);
	SparkDeviceFree(&experts);
}

static float Ue4m3(uint8_t code)
{
	const uint32_t value = code & 0x7fu, exponent = value >> 3, mantissa = value & 7u;
	if ( value == 0x7fu )
		return(448.0f);
	if ( exponent == 0u )
		return((float)ldexp((double)mantissa / 8.0,-6));
	return((float)ldexp(1.0 + (double)mantissa / 8.0,(int)exponent - 7));
}

static void TestLinearRoutedNvfp4(uint32_t rows, uint32_t K, uint32_t N)
{
	enum { EXPERTS = 16u, TOP = 10u };
	const uint32_t routes = rows * TOP, groups = K / SPARK_NVFP4_GROUP, chunks = K / SPARK_NVFP4_CHUNK, lanes = SPARK_NVFP4_LANES(chunks);
	SparkDeviceBuffer x, w, scale, global, y, experts;
	uint16_t *xv = (uint16_t *)Shared(&x,(uint64_t)rows * K * sizeof(uint16_t),"nvfp4 routed x");
	uint8_t *wv = (uint8_t *)Shared(&w,(uint64_t)EXPERTS * N * (K / 2u),"nvfp4 routed w");
	uint8_t *sv = (uint8_t *)Shared(&scale,(uint64_t)EXPERTS * N * groups,"nvfp4 routed scale");
	float *gv = (float *)Shared(&global,EXPERTS * sizeof(float),"nvfp4 routed global scale");
	uint16_t *yv = (uint16_t *)Shared(&y,(uint64_t)routes * N * sizeof(uint16_t),"nvfp4 routed y");
	uint32_t *ev = (uint32_t *)Shared(&experts,routes * sizeof(uint32_t),"nvfp4 routed experts");
	SparkGemvParams params;
	Check clean, corrupted;
	char shape[80];
	uint64_t index;
	uint32_t pass, route, n, sub, c, j, step;
	FillBf16(xv,(uint64_t)rows * K,1.0);
	for ( index = 0u; index < (uint64_t)EXPERTS * N * (K / 2u); index++ )
		wv[index] = (uint8_t)(NextRandom() & 0xffu);
	for ( index = 0u; index < (uint64_t)EXPERTS * N * groups; index++ )
		sv[index] = (uint8_t)(40u + NextRandom() % 48u);
	for ( index = 0u; index < EXPERTS; index++ )
		gv[index] = (float)(1e-3 * (1.0 + Uniform()));
	for ( route = 0u; route < routes; route++ )
		ev[route] = (route * 7u + 3u) % EXPERTS;
	memset(&params,0,sizeof(params));
	params.rows = routes;
	params.input_dimension = K;
	params.output_dimension = N;
	params.input_stride = K;
	params.output_stride = N;
	params.route_divisor = TOP;
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted;
		const uint32_t victim = routes - 1u;
		memset(check,0,sizeof(*check));
		if ( pass == 1u )
			ev[victim] = (ev[victim] + 1u) % EXPERTS;
		if ( !Run(SparkOpsLinearRoutedNvfp4(&ops,queue,Whole(&x),Whole(&w),Whole(&scale),Whole(&global),Whole(&y),Whole(&experts),EXPERTS,&params),
			"linear_routed_nvfp4") )
			break;
		if ( pass == 1u )
			ev[victim] = (ev[victim] + EXPERTS - 1u) % EXPERTS;
		for ( route = 0u; route < routes; route++ )
			for ( n = 0u; n < N; n++ )
			{
				const uint64_t neuron = (uint64_t)ev[route] * N + n;
				const uint16_t *row = xv + (uint64_t)(route / TOP) * K;
				float acc[32], next[32];
				for ( sub = 0u; sub < lanes; sub++ )
				{
					acc[sub] = 0.0f;
					for ( c = sub; c < chunks; c += lanes )
					{
						float low = 0.0f, high = 0.0f;
						for ( j = 0u; j < SPARK_NVFP4_CHUNK; j++ )
						{
							const uint8_t byte = wv[neuron * (K / 2u) + c * (SPARK_NVFP4_CHUNK / 2u) + j / 2u];
							const float weight = (float)E2m1((j % 2u) == 0u ? byte & 15u : byte >> 4u), value = Bf16(row[c * SPARK_NVFP4_CHUNK + j]);
							if ( j < SPARK_NVFP4_GROUP )
								low = fmaf(weight,value,low);
							else
								high = fmaf(weight,value,high);
						}
						const float low_scale = Ue4m3(sv[neuron * groups + 2u * c]) * gv[ev[route]];
						const float high_scale = Ue4m3(sv[neuron * groups + 2u * c + 1u]) * gv[ev[route]];
						acc[sub] = fmaf(high_scale,high,fmaf(low_scale,low,acc[sub]));
					}
				}
				for ( step = lanes / 2u; step > 0u; step >>= 1u )
				{
					for ( sub = 0u; sub < lanes; sub++ )
						next[sub] = acc[sub] + acc[sub ^ step];
					memcpy(acc,next,lanes * sizeof(float));
				}
				Observe(check,Bf16(yv[(uint64_t)route * N + n]),Bf16(ToBf16(acc[0])),0.0);
			}
	}
	snprintf(shape,sizeof(shape),"rows %u x top 10, K %u -> N %u, %u lanes",rows,K,N,lanes);
	Report("linear_routed_nvfp4",shape,&clean,&corrupted,"exact: CUDA's skinny lanes, chunk order, fma chain and xor reduction");
	SparkDeviceFree(&x);
	SparkDeviceFree(&w);
	SparkDeviceFree(&scale);
	SparkDeviceFree(&global);
	SparkDeviceFree(&y);
	SparkDeviceFree(&experts);
}

static void TestSharedExpert(uint32_t rows)
{
	enum { WIDTH = 2560u, TOP = 10u };
	static const double factors[3] = { 1.0 - 2.0 * FUNCTION_ERROR, 1.0, 1.0 + 2.0 * FUNCTION_ERROR };
	SparkDeviceBuffer outs, shared, combined, logits;
	uint16_t *ov = (uint16_t *)Shared(&outs,(uint64_t)rows * TOP * WIDTH * 2u,"shared expert routes");
	uint16_t *sv = (uint16_t *)Shared(&shared,(uint64_t)rows * WIDTH * 2u,"shared expert rows");
	uint16_t *cv = (uint16_t *)Shared(&combined,(uint64_t)rows * WIDTH * 2u,"shared expert combined");
	uint16_t *lv = (uint16_t *)Shared(&logits,(uint64_t)rows * 2u,"shared expert gate logits");
	uint16_t *original = (uint16_t *)malloc((uint64_t)rows * WIDTH * 2u);
	SparkRouteParams route;
	Check clean, corrupted;
	char shape[64];
	uint32_t pass, row, i, k;
	if ( original == 0 )
	{
		printf("FAIL shared expert: test buffer\n");
		failures++;
		return;
	}
	FillBf16(ov,(uint64_t)rows * TOP * WIDTH,1.0);
	FillBf16(sv,(uint64_t)rows * WIDTH,1.0);
	FillBf16(lv,rows,2.0);
	memcpy(original,sv,(size_t)rows * WIDTH * 2u);
	memset(&route,0,sizeof(route));
	route.rows = rows;
	route.top_k = TOP;
	route.width = WIDTH;
	route.logit_stride = 1u;
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted;
		memset(check,0,sizeof(*check));
		memcpy(sv,original,(size_t)rows * WIDTH * 2u);
		if ( pass == 1u )
			lv[rows - 1u] = ToBf16(Bf16(lv[rows - 1u]) + 3.0f);
		if ( !Run(SparkOpsSigmoidGateRows(&ops,queue,Whole(&shared),Whole(&logits),&route),"sigmoid_gate_rows") )
			break;
		if ( pass == 1u )
			lv[rows - 1u] = ToBf16(Bf16(lv[rows - 1u]) - 3.0f);
		for ( row = 0u; row < rows; row++ )
			for ( i = 0u; i < WIDTH; i++ )
			{
				const double v = Bf16(original[(uint64_t)row * WIDTH + i]), sigma = Sigmoid(Bf16(lv[row])), expected = RoundBf16(v * sigma);
				double tolerance = 0.0;
				for ( uint32_t f = 0u; f < 3u; f++ )
					tolerance = fmax(tolerance,fabs(RoundBf16(v * sigma * factors[f]) - expected));
				Observe(check,Bf16(sv[(uint64_t)row * WIDTH + i]),expected,tolerance);
			}
	}
	snprintf(shape,sizeof(shape),"rows %u x 2560",rows);
	Report("sigmoid_gate_rows",shape,&clean,&corrupted,"bf16(v sigmoid(bf16 logit)): sigmoid to 2*16 eps32");
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted;
		const uint16_t saved = sv[(uint64_t)(rows - 1u) * WIDTH + 13u];
		memset(check,0,sizeof(*check));
		if ( pass == 1u )
			sv[(uint64_t)(rows - 1u) * WIDTH + 13u] = ToBf16(Bf16(saved) + 2.0f);
		if ( !Run(SparkOpsRouteCombineShared(&ops,queue,Whole(&outs),Whole(&shared),Whole(&combined),&route),"route_combine_shared") )
			break;
		sv[(uint64_t)(rows - 1u) * WIDTH + 13u] = saved;
		for ( row = 0u; row < rows; row++ )
			for ( i = 0u; i < WIDTH; i++ )
			{
				float total = 0.0f;
				for ( k = 0u; k < TOP; k++ )
					total += Bf16(ov[((uint64_t)row * TOP + k) * WIDTH + i]);
				total += Bf16(sv[(uint64_t)row * WIDTH + i]);
				Observe(check,Bf16(cv[(uint64_t)row * WIDTH + i]),Bf16(ToBf16(total)),0.0);
			}
	}
	snprintf(shape,sizeof(shape),"rows %u x top 10 + shared, width 2560",rows);
	Report("route_combine_shared",shape,&clean,&corrupted,"exact: routes in order, then the shared row, in FP32, rounded once");
	free(original);
	SparkDeviceFree(&outs);
	SparkDeviceFree(&shared);
	SparkDeviceFree(&combined);
	SparkDeviceFree(&logits);
}

static int64_t NgramWrapMul(int64_t a, int64_t b)
{
	return((int64_t)((uint64_t)a * (uint64_t)b));
}

static int32_t NgramMapped(uint32_t token, uint32_t mapped)
{
	return(mapped == 0u ? (int32_t)token : token == 13u ? -1 : (int32_t)((token * 7u + 3u) % 50u));
}

static void TestNgram(uint32_t mapped)
{
	enum { ROWS = 8u, SEQUENCES = 2u, ORDERS = 2u, HEADS = 8u, COLUMNS = ORDERS * HEADS, DIM = 160u, STRIDE = 4u, PRIME = 1009u, EOS = 7u, MAP = 64u, PAD = 2u };
	static const uint32_t tokens_init[ROWS] = { 11u, 12u, 7u, 13u, 14u, 21u, 22u, 23u };
	static const uint32_t positions_init[ROWS] = { 0u, 1u, 2u, 3u, 4u, 10u, 11u, 12u };
	SparkDeviceBuffer tokens, positions, begin, state, history, multipliers, primes, offsets, ids, payload, scale, embed, token_map;
	uint32_t *tv = (uint32_t *)Shared(&tokens,ROWS * 4u,"ngram tokens");
	uint32_t *pv = (uint32_t *)Shared(&positions,ROWS * 4u,"ngram positions");
	uint32_t *bv = (uint32_t *)Shared(&begin,(SEQUENCES + 1u) * 4u,"ngram row begin");
	uint32_t *sv = (uint32_t *)Shared(&state,SEQUENCES * 4u,"ngram slots");
	int32_t *hv = (int32_t *)Shared(&history,2u * STRIDE * 4u,"ngram history");
	int64_t *mv = (int64_t *)Shared(&multipliers,(ORDERS + 1u) * 8u,"ngram multipliers");
	int64_t *qv = (int64_t *)Shared(&primes,COLUMNS * 8u,"ngram primes");
	int64_t *ov = (int64_t *)Shared(&offsets,COLUMNS * 8u,"ngram offsets");
	int64_t *iv = (int64_t *)Shared(&ids,ROWS * COLUMNS * 8u,"ngram ids");
	uint8_t *yv = (uint8_t *)Shared(&payload,(uint64_t)COLUMNS * PRIME * DIM,"ngram table");
	float *fv = (float *)Shared(&scale,mapped != 0u ? (uint64_t)COLUMNS * PRIME * (DIM / 32u) : 4u,"ngram scale");
	uint8_t *block_scale = (uint8_t *)fv;
	int32_t *map = (int32_t *)Shared(&token_map,MAP * 4u,"ngram token map");
	const int32_t block_token = mapped != 0u ? -1 : (int32_t)EOS, pad_token = mapped != 0u ? (int32_t)PAD : (int32_t)EOS;
	const uint32_t block_from = mapped != 0u ? 0u : 1u;
	uint16_t *ev = (uint16_t *)Shared(&embed,ROWS * COLUMNS * DIM * 2u,"ngram embed");
	SparkOpsSequences sequences;
	SparkNgramParams params;
	Check clean, corrupted;
	int64_t expected[ROWS][COLUMNS];
	uint32_t pass, row, column, c;
	uint64_t index;
	memcpy(tv,tokens_init,sizeof(tokens_init));
	memcpy(pv,positions_init,sizeof(positions_init));
	bv[0] = 0u;
	bv[1] = 5u;
	bv[2] = ROWS;
	sv[0] = 1u;
	sv[1] = 0u;
	for ( index = 0u; index <= ORDERS; index++ )
		mv[index] = (int64_t)(NextRandom() | 1u);
	for ( column = 0u; column < COLUMNS; column++ )
	{
		qv[column] = PRIME - 2u * column;
		ov[column] = (int64_t)column * PRIME;
	}
	for ( index = 0u; index < (uint64_t)COLUMNS * PRIME * DIM; index++ )
		yv[index] = (uint8_t)(NextRandom() & 0x7eu);
	if ( mapped != 0u )
		for ( index = 0u; index < (uint64_t)COLUMNS * PRIME * (DIM / 32u); index++ )
			block_scale[index] = (uint8_t)(120u + NextRandom() % 15u);
	else
		fv[0] = 0.375f;
	for ( index = 0u; index < MAP; index++ )
		map[index] = NgramMapped((uint32_t)index,mapped);
	for ( row = 0u; row < ROWS; row++ )
	{
		const uint32_t lane = row < 5u ? 0u : 1u, begin_row = lane == 0u ? 0u : 5u, into = row - begin_row, slot = lane == 0u ? 1u : 0u;
		const int32_t carried[2] = { 31, 32 };
		int64_t shifted[ORDERS + 1u];
		uint32_t blocked = 0u, shift, order;
		for ( shift = 0u; shift <= ORDERS; shift++ )
		{
			int32_t source = -1;
			if ( positions_init[row] >= shift )
				source = shift <= into ? NgramMapped(tokens_init[begin_row + into - shift],mapped) : (slot == 0u ? carried[shift - into - 1u] : 0);
			if ( positions_init[row] < shift || (shift >= block_from && source == block_token) )
				blocked = 1u;
			shifted[shift] = blocked != 0u ? (int64_t)pad_token : source;
		}
		int64_t rolling = NgramWrapMul(shifted[0],mv[0]);
		for ( order = 1u; order <= ORDERS; order++ )
		{
			rolling ^= NgramWrapMul(shifted[order],mv[order]);
			for ( uint32_t head = 0u; head < HEADS; head++ )
				expected[row][(order - 1u) * HEADS + head] = rolling % qv[(order - 1u) * HEADS + head] + ov[(order - 1u) * HEADS + head];
		}
	}
	memset(&params,0,sizeof(params));
	params.rows = ROWS;
	params.sequences = SEQUENCES;
	params.orders = ORDERS;
	params.heads = HEADS;
	params.pad_token = pad_token;
	params.block_token = block_token;
	params.block_from = block_from;
	params.history_stride = STRIDE;
	params.head_dimension = DIM;
	params.commit = 1u;
	params.table_rows = (uint64_t)COLUMNS * PRIME;
	memset(&sequences,0,sizeof(sequences));
	sequences.state_index = Whole(&state);
	sequences.row_begin = Whole(&begin);
	sequences.sequences = SEQUENCES;
	sequences.commit = 1u;
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted;
		memset(check,0,sizeof(*check));
		memset(hv,0,2u * STRIDE * 4u);
		hv[0] = 31;
		hv[1] = 32;
		if ( pass == 1u )
			tv[6] = tokens_init[6] + 1u;
		if ( !Run(mapped != 0u ? SparkOpsNgramHashMapped(&ops,queue,Whole(&tokens),Whole(&token_map),Whole(&positions),&sequences,Whole(&history),
			Whole(&multipliers),Whole(&primes),Whole(&offsets),Whole(&ids),&params) : SparkOpsNgramHash(&ops,queue,Whole(&tokens),Whole(&positions),&sequences,
			Whole(&history),Whole(&multipliers),Whole(&primes),Whole(&offsets),Whole(&ids),&params),"ngram_hash") )
			break;
		if ( !Run(mapped != 0u ? SparkOpsNgramGatherE8m0(&ops,queue,Whole(&ids),Whole(&payload),Whole(&scale),Whole(&embed),&params) :
			SparkOpsNgramGatherFp8(&ops,queue,Whole(&ids),Whole(&payload),Whole(&scale),Whole(&embed),&params),"ngram_gather_fp8") )
			break;
		if ( !Run(mapped != 0u ? SparkOpsNgramHistoryMapped(&ops,queue,Whole(&tokens),0,Whole(&token_map),&sequences,Whole(&history),&params) :
			SparkOpsNgramHistory(&ops,queue,Whole(&tokens),0,&sequences,Whole(&history),&params),"ngram_history") )
			break;
		tv[6] = tokens_init[6];
		for ( row = 0u; row < ROWS; row++ )
			for ( column = 0u; column < COLUMNS; column++ )
			{
				const int64_t id = expected[row][column];
				Observe(check,(double)iv[row * COLUMNS + column],(double)id,0.0);
				for ( c = 0u; c < DIM; c++ )
				{
					const double factor = mapped != 0u && id >= 0 ? ldexp(1.0,(int)block_scale[(uint64_t)id * (DIM / 32u) + c / 32u] - 127) : fv[0];
					const double value = id >= 0 && (uint64_t)id < params.table_rows ? Bf16(ToBf16((float)(E4m3(yv[(uint64_t)id * DIM + c]) * factor))) : 0.0;
					Observe(check,Bf16(ev[((uint64_t)row * COLUMNS + column) * DIM + c]),value,0.0);
				}
			}
		Observe(check,hv[STRIDE],NgramMapped(14u,mapped),0.0);
		Observe(check,hv[STRIDE + 1u],NgramMapped(13u,mapped),0.0);
		Observe(check,hv[0],NgramMapped(23u,mapped),0.0);
		Observe(check,hv[1],NgramMapped(22u,mapped),0.0);
	}
	Report(mapped != 0u ? "ngram_mapped_e8m0" : "ngram_hash_gather_history",mapped != 0u ? "2 sequences, 8 rows, 2 orders x 8 heads, token map, e8m0 rows of 160" :
		"2 sequences, 8 rows, 2 orders x 8 heads, fp8 rows of 160",&clean,&corrupted,mapped != 0u ?
		"exact: CUDA's hash with the token map applied (a dead token blocks, pad 2), e4m3 x 2^(e - 127) per 32, mapped last tokens kept" :
		"exact: CUDA's hash (int64 wrap, C remainder, EOS blocking, carried history), e4m3 x scale rows, last tokens kept");
	SparkDeviceFree(&tokens);
	SparkDeviceFree(&positions);
	SparkDeviceFree(&begin);
	SparkDeviceFree(&state);
	SparkDeviceFree(&history);
	SparkDeviceFree(&multipliers);
	SparkDeviceFree(&primes);
	SparkDeviceFree(&offsets);
	SparkDeviceFree(&ids);
	SparkDeviceFree(&payload);
	SparkDeviceFree(&scale);
	SparkDeviceFree(&embed);
	SparkDeviceFree(&token_map);
}

static void TestMimoKernels(uint32_t rows)
{
	enum { DIM = 4096u, FFN = 2048u, EXPERTS = 256u, TOP = 8u };
	const uint32_t routes = rows * TOP;
	SparkDeviceBuffer gate_up, act, outs, weights, combined, logits, bias, experts, route_weights, hidden, norm_weight, normed;
	uint16_t *gv = (uint16_t *)Shared(&gate_up,(uint64_t)rows * 2u * FFN * 2u,"mimo gate up");
	uint16_t *av = (uint16_t *)Shared(&act,(uint64_t)rows * FFN * 2u,"mimo act");
	uint16_t *ov = (uint16_t *)Shared(&outs,(uint64_t)routes * DIM * 2u,"mimo expert outputs");
	float *wv = (float *)Shared(&weights,(uint64_t)routes * sizeof(float),"mimo route weights in");
	uint16_t *cv = (uint16_t *)Shared(&combined,(uint64_t)rows * DIM * 2u,"mimo combined");
	float *lv = (float *)Shared(&logits,(uint64_t)rows * EXPERTS * sizeof(float),"mimo router logits");
	float *bv = (float *)Shared(&bias,EXPERTS * sizeof(float),"mimo router bias");
	uint32_t *ev = (uint32_t *)Shared(&experts,(uint64_t)routes * sizeof(uint32_t),"mimo chosen experts");
	float *rv = (float *)Shared(&route_weights,(uint64_t)routes * sizeof(float),"mimo chosen weights");
	uint16_t *hv = (uint16_t *)Shared(&hidden,(uint64_t)rows * DIM * 2u,"mimo hidden");
	uint16_t *nw = (uint16_t *)Shared(&norm_weight,DIM * 2u,"mimo norm weight");
	uint16_t *nv = (uint16_t *)Shared(&normed,(uint64_t)rows * DIM * 2u,"mimo normed");
	SparkSiluMulParams silu;
	SparkRouteParams route;
	SparkNormParams norm;
	Check clean, corrupted;
	char shape[64];
	uint32_t pass, row, i, k, tree;
	FillBf16(gv,(uint64_t)rows * 2u * FFN,2.0);
	FillBf16(ov,(uint64_t)routes * DIM,1.0);
	FillBf16(hv,(uint64_t)rows * DIM,2.0);
	FillBf16(nw,DIM,1.0);
	for ( i = 0u; i < routes; i++ )
		wv[i] = (float)fabs(Normal()) / (float)TOP;
	for ( i = 0u; i < rows * EXPERTS; i++ )
		lv[i] = (float)(2.0 * Normal());
	for ( i = 0u; i < EXPERTS; i++ )
		bv[i] = (float)(0.1 * Normal());
	memset(&silu,0,sizeof(silu));
	silu.rows = rows;
	silu.dimension = FFN;
	silu.input_stride = 2u * FFN;
	silu.output_stride = FFN;
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted;
		const uint16_t saved = gv[(uint64_t)(rows - 1u) * 2u * FFN + 7u];
		memset(check,0,sizeof(*check));
		if ( pass == 1u )
			gv[(uint64_t)(rows - 1u) * 2u * FFN + 7u] = ToBf16(Bf16(saved) + 4.0f);
		if ( !Run(SparkOpsGatedMul(&ops,queue,Whole(&gate_up),Whole(&act),&silu,SPARK_GATED_SILU_ROUNDED),"silu_rounded_mul") )
			break;
		gv[(uint64_t)(rows - 1u) * 2u * FFN + 7u] = saved;
		for ( row = 0u; row < rows; row++ )
			for ( i = 0u; i < FFN; i++ )
			{
				const double g = Bf16(gv[(uint64_t)row * 2u * FFN + i]), u = Bf16(gv[(uint64_t)row * 2u * FFN + FFN + i]);
				const double activated = RoundBf16(Silu(g)), y = RoundBf16(activated * u);
				Observe(check,Bf16(av[(uint64_t)row * FFN + i]),y,UNIT_BF16 * fabs(y) + fabs(u) * FlipSlack(Silu(g),2.0 * FUNCTION_ERROR));
			}
	}
	snprintf(shape,sizeof(shape),"rows %u, ffn 2048",rows);
	Report("silu_rounded_mul",shape,&clean,&corrupted,"bf16(bf16(silu(g)) u): u|y| + |u| flip slack of the silu rounding");
	silu.limit = 3.0f;
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted;
		const uint16_t saved = gv[(uint64_t)(rows - 1u) * 2u * FFN + 7u];
		memset(check,0,sizeof(*check));
		if ( pass == 1u )
			gv[(uint64_t)(rows - 1u) * 2u * FFN + 7u] = ToBf16(Bf16(saved) - 4.0f);
		if ( !Run(SparkOpsGatedMul(&ops,queue,Whole(&gate_up),Whole(&act),&silu,SPARK_GATED_SILU_ROUNDED_CLAMP),"silu_rounded_clamp_mul") )
			break;
		gv[(uint64_t)(rows - 1u) * 2u * FFN + 7u] = saved;
		for ( row = 0u; row < rows; row++ )
			for ( i = 0u; i < FFN; i++ )
			{
				const double g = Bf16(gv[(uint64_t)row * 2u * FFN + i]), u = fmin(fmax(Bf16(gv[(uint64_t)row * 2u * FFN + FFN + i]),-3.0),3.0);
				const double activated = fmin(RoundBf16(Silu(g)),3.0), y = RoundBf16(activated * u);
				Observe(check,Bf16(av[(uint64_t)row * FFN + i]),y,UNIT_BF16 * fabs(y) + fabs(u) * FlipSlack(Silu(g),2.0 * FUNCTION_ERROR));
			}
	}
	silu.limit = 0.0f;
	Report("silu_rounded_clamp_mul",shape,&clean,&corrupted,"bf16(min(bf16(silu(g)), 3) clamp(u, 3)): u|y| + |u| flip slack of the silu rounding");
	memset(&route,0,sizeof(route));
	route.rows = rows;
	route.top_k = TOP;
	route.width = DIM;
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted;
		const float saved = wv[routes - 1u];
		memset(check,0,sizeof(*check));
		if ( pass == 1u )
			wv[routes - 1u] = saved + 1.0f;
		if ( !Run(SparkOpsRouteCombineWeighted(&ops,queue,Whole(&outs),Whole(&weights),Whole(&combined),&route),"route_combine_weighted") )
			break;
		wv[routes - 1u] = saved;
		for ( row = 0u; row < rows; row++ )
			for ( i = 0u; i < DIM; i++ )
			{
				float total = 0.0f;
				for ( k = 0u; k < TOP; k++ )
					total = fmaf(Bf16(ov[((uint64_t)row * TOP + k) * DIM + i]),wv[row * TOP + k],total);
				Observe(check,Bf16(cv[(uint64_t)row * DIM + i]),Bf16(ToBf16(total)),0.0);
			}
	}
	snprintf(shape,sizeof(shape),"rows %u x top 8, width 4096",rows);
	Report("route_combine_weighted",shape,&clean,&corrupted,"exact: an FP32 FMA chain in route order, one bf16 rounding");
	route.experts = EXPERTS;
	route.logit_stride = EXPERTS;
	for ( tree = 0u; tree < 2u; tree++ )
	{
		route.tree_sum = tree;
		for ( pass = 0u; pass < 2u; pass++ )
		{
			Check *check = pass == 0u ? &clean : &corrupted;
			memset(check,0,sizeof(*check));
			if ( !Run(SparkOpsRouteSigmoid(&ops,queue,Whole(&logits),Whole(&bias),Whole(&experts),Whole(&route_weights),&route),"route_sigmoid") )
				break;
			for ( row = 0u; row < rows; row++ )
			{
				double score[EXPERTS], selection[EXPERTS], total = 0.0;
				uint32_t chosen[TOP], pick, expert;
				for ( expert = 0u; expert < EXPERTS; expert++ )
				{
					score[expert] = Sigmoid(lv[row * EXPERTS + expert]);
					selection[expert] = (double)(float)score[expert] + bv[expert];
				}
				for ( pick = 0u; pick < TOP; pick++ )
				{
					uint32_t best = 0u;
					for ( expert = 1u; expert < EXPERTS; expert++ )
						if ( selection[expert] > selection[best] )
							best = expert;
					chosen[pick] = best;
					selection[best] = -INFINITY;
					total += score[best];
				}
				for ( pick = 0u; pick < TOP; pick++ )
				{
					const uint32_t got = pass == 1u && pick == TOP - 1u ? (ev[row * TOP + pick] + 1u) % EXPERTS : ev[row * TOP + pick];
					const double weight = score[chosen[pick]] / total;
					Observe(check,(double)got,(double)chosen[pick],0.0);
					Observe(check,rv[row * TOP + pick],weight,8.0 * FUNCTION_ERROR * weight);
				}
			}
		}
		snprintf(shape,sizeof(shape),"rows %u, 256 experts, top 8, bias%s",rows,tree != 0u ? ", tree sum" : "");
		Report("route_sigmoid",shape,&clean,&corrupted,"experts exact; weights to 8*16 eps32 relative");
	}
	memset(&norm,0,sizeof(norm));
	norm.rows = rows;
	norm.dimension = DIM;
	norm.input_stride = norm.output_stride = DIM;
	norm.epsilon = 1e-6f;
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted;
		const uint16_t saved = hv[(uint64_t)(rows - 1u) * DIM + 11u];
		memset(check,0,sizeof(*check));
		if ( pass == 1u )
			hv[(uint64_t)(rows - 1u) * DIM + 11u] = ToBf16(Bf16(saved) * -4.0f);
		if ( !Run(SparkOpsRmsNormBf16(&ops,queue,Whole(&hidden),Whole(&norm_weight),Whole(&normed),&norm),"rmsnorm_bf16") )
			break;
		hv[(uint64_t)(rows - 1u) * DIM + 11u] = saved;
		for ( row = 0u; row < rows; row++ )
		{
			double square = 0.0;
			for ( i = 0u; i < DIM; i++ )
				square += (double)Bf16(hv[(uint64_t)row * DIM + i]) * Bf16(hv[(uint64_t)row * DIM + i]);
			const double scale = 1.0 / sqrt(square / DIM + 1e-6);
			for ( i = 0u; i < DIM; i++ )
			{
				const double exact = Bf16(hv[(uint64_t)row * DIM + i]) * scale, w = Bf16(nw[i]), y = RoundBf16(RoundBf16(exact) * w);
				const double slack = fabs(w) * FlipSlack(exact,Gamma(DIM) + FUNCTION_ERROR + 3.0 * UNIT_F32);
				Observe(check,Bf16(nv[(uint64_t)row * DIM + i]),y,UNIT_BF16 * fabs(y) + slack + (slack != 0.0 ? UNIT_BF16 * fabs(y) : 0.0));
			}
		}
	}
	snprintf(shape,sizeof(shape),"rows %u, dim 4096, bf16 weight",rows);
	Report("rmsnorm_bf16",shape,&clean,&corrupted,"bf16(bf16(x s) w): u|y| + |w| flip slack of the first rounding");
	SparkDeviceFree(&gate_up);
	SparkDeviceFree(&act);
	SparkDeviceFree(&outs);
	SparkDeviceFree(&weights);
	SparkDeviceFree(&combined);
	SparkDeviceFree(&logits);
	SparkDeviceFree(&bias);
	SparkDeviceFree(&experts);
	SparkDeviceFree(&route_weights);
	SparkDeviceFree(&hidden);
	SparkDeviceFree(&norm_weight);
	SparkDeviceFree(&normed);
}

static double HyperGate(double value, double sigmoid_factor)
{
	const double scaled = RoundBf16(value / 4.0);
	return(RoundBf16(scaled * Sigmoid(scaled) * sigmoid_factor));
}

static double HyperInjectWeight(double logit, double sigmoid_factor)
{
	return(RoundBf16(2.0 * RoundBf16(Sigmoid(RoundBf16(logit / 4.0)) * sigmoid_factor)));
}

static double HyperKeyGate(double total, double sigmoid_factor)
{
	const double score = RoundBf16(RoundBf16(total) / sqrt(2560.0));
	const double magnitude = RoundBf16(sqrt(fmax(fabs(score),1e-6)));
	return(RoundBf16(Sigmoid(score < 0.0 ? -magnitude : (score > 0.0 ? magnitude : 0.0)) * sigmoid_factor));
}

static void TestHcKernels(uint32_t rows, uint32_t mixes)
{
	enum { STREAMS = 4u, WIDTH = 6144u, THREADS = 256u };
	const uint32_t flat = STREAMS * WIDTH, terms = flat / THREADS + 5u + THREADS / 32u;
	const double norm_epsilon = 1e-5, hc_epsilon = 1e-6, magnitude = 2.0;
	SparkDeviceBuffer streams, fn, base, scale, post, mixed, output;
	uint16_t *sv = (uint16_t *)Shared(&streams,(uint64_t)rows * flat * 2u,"hc streams");
	float *fv = (float *)Shared(&fn,(uint64_t)mixes * flat * sizeof(float),"hc fn");
	float *bv = (float *)Shared(&base,mixes * sizeof(float),"hc base");
	float *cv = (float *)Shared(&scale,2u * sizeof(float),"hc scale");
	float *pv = (float *)Shared(&post,(uint64_t)rows * STREAMS * sizeof(float),"hc post");
	uint16_t *mv = (uint16_t *)Shared(&mixed,(uint64_t)rows * WIDTH * 2u,"hc mixed");
	uint16_t *ov = (uint16_t *)Shared(&output,(uint64_t)rows * WIDTH * 2u,"hc output");
	SparkHcParams params;
	Check clean, corrupted, post_clean, post_corrupted;
	char shape[80];
	uint64_t index;
	uint32_t pass, row, s, d, m;
	FillBf16(sv,(uint64_t)rows * flat,1.0);
	for ( index = 0u; index < (uint64_t)mixes * flat; index++ )
		fv[index] = (float)(0.02 * Normal());
	for ( m = 0u; m < mixes; m++ )
		bv[m] = (float)(0.5 * Normal());
	cv[0] = 0.7f;
	cv[1] = 1.3f;
	FillBf16(ov,(uint64_t)rows * WIDTH,1.0);
	memset(&params,0,sizeof(params));
	params.rows = rows;
	params.streams = STREAMS;
	params.width = WIDTH;
	params.mixes = mixes;
	params.norm_epsilon = (float)norm_epsilon;
	params.hc_epsilon = (float)hc_epsilon;
	params.post_magnitude = (float)magnitude;
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted, *post_check = pass == 0u ? &post_clean : &post_corrupted;
		const uint64_t poke = (uint64_t)(rows - 1u) * flat + 2u * WIDTH + 777u;
		const uint16_t saved = sv[poke];
		memset(check,0,sizeof(*check));
		memset(post_check,0,sizeof(*post_check));
		if ( pass == 1u )
			sv[poke] = ToBf16(Bf16(saved) + (Bf16(saved) >= 0.0f ? -8.0f : 8.0f));
		if ( !Run(SparkOpsHcMix(&ops,queue,Whole(&streams),Whole(&fn),Whole(&base),Whole(&scale),Whole(&post),Whole(&mixed),&params),
			mixes == 8u ? "hc_mix8" : "hc_mix4") )
			break;
		sv[poke] = saved;
		for ( row = 0u; row < rows; row++ )
		{
			double dot[8], dot_magnitude[8], square = 0.0, weight[STREAMS], weight_error[STREAMS], inverse;
			for ( m = 0u; m < mixes; m++ )
				dot[m] = dot_magnitude[m] = 0.0;
			for ( index = 0u; index < flat; index++ )
			{
				const double x = Bf16(sv[(uint64_t)row * flat + index]);
				for ( m = 0u; m < mixes; m++ )
				{
					dot[m] += x * fv[(uint64_t)m * flat + index];
					dot_magnitude[m] += fabs(x * fv[(uint64_t)m * flat + index]);
				}
				square += x * x;
			}
			inverse = 1.0 / sqrt(square / flat + norm_epsilon);
			for ( s = 0u; s < STREAMS; s++ )
			{
				const double argument = dot[s] * inverse * cv[0] + bv[s];
				weight[s] = Sigmoid(argument) + hc_epsilon;
				weight_error[s] = 0.25 * (Gamma(terms) * dot_magnitude[s] * inverse * cv[0] + 8.0 * UNIT_F32 * (fabs(argument) + fabs(bv[s]))) +
					4.0 * FUNCTION_ERROR * weight[s];
				if ( mixes > STREAMS )
				{
					const double post_argument = dot[STREAMS + s] * inverse * cv[1] + bv[STREAMS + s];
					const double expected = magnitude * Sigmoid(post_argument) + hc_epsilon;
					Observe(post_check,pv[(uint64_t)row * STREAMS + s],expected,0.5 * magnitude * (Gamma(terms) * dot_magnitude[STREAMS + s] * inverse * cv[1] +
						8.0 * UNIT_F32 * (fabs(post_argument) + fabs(bv[STREAMS + s]))) + 4.0 * FUNCTION_ERROR * expected);
				}
			}
			for ( d = 0u; d < WIDTH; d++ )
			{
				double y = 0.0, slack = 0.0;
				for ( s = 0u; s < STREAMS; s++ )
				{
					const double x = Bf16(sv[(uint64_t)row * flat + s * WIDTH + d]);
					y += weight[s] * x;
					slack += fabs(x) * weight_error[s] + Gamma(STREAMS) * fabs(weight[s] * x);
				}
				Observe(check,Bf16(mv[(uint64_t)row * WIDTH + d]),y,UNIT_BF16 * fabs(y) + slack);
			}
		}
	}
	snprintf(shape,sizeof(shape),"rows %u, 4 streams x 6144, %u mixes",rows,mixes);
	Report(mixes == 8u ? "hc_mix8" : "hc_mix4",shape,&clean,&corrupted,"u|y| + sum_s |x_s| dw_s, dw from gamma_(flat/256 + 5 + 8) on the mix dots");
	if ( mixes > STREAMS )
		Report("hc_mix8 post",shape,&post_clean,&post_corrupted,"2 sigmoid slope x gamma_(flat/256 + 5 + 8) on the post dots + 4*16 eps32");
	if ( mixes > STREAMS )
	{
		for ( pass = 0u; pass < 2u; pass++ )
		{
			Check *check = pass == 0u ? &clean : &corrupted;
			uint16_t *before = (uint16_t *)malloc((size_t)rows * flat * 2u);
			const uint64_t poke = (uint64_t)(rows - 1u) * WIDTH + 1234u;
			const uint16_t saved = ov[poke];
			memcpy(before,sv,(size_t)rows * flat * 2u);
			memset(check,0,sizeof(*check));
			if ( pass == 1u )
				ov[poke] = ToBf16(Bf16(saved) + (Bf16(saved) >= 0.0f ? -8.0f : 8.0f));
			if ( !Run(SparkOpsHcPost(&ops,queue,Whole(&streams),Whole(&post),Whole(&output),&params),"hc_post") )
			{
				free(before);
				break;
			}
			ov[poke] = saved;
			for ( row = 0u; row < rows; row++ )
				for ( s = 0u; s < STREAMS; s++ )
					for ( d = 0u; d < WIDTH; d++ )
					{
						const uint64_t at = (uint64_t)row * flat + s * WIDTH + d;
						const double y = (double)pv[(uint64_t)row * STREAMS + s] * Bf16(ov[(uint64_t)row * WIDTH + d]) + Bf16(before[at]);
						Observe(check,Bf16(sv[at]),y,UNIT_BF16 * fabs(y));
					}
			memcpy(sv,before,(size_t)rows * flat * 2u);
			free(before);
		}
		Report("hc_post",shape,&clean,&corrupted,"u|y|: bf16(fma(post, out, stream)), one rounding");
	}
	SparkDeviceFree(&streams);
	SparkDeviceFree(&fn);
	SparkDeviceFree(&base);
	SparkDeviceFree(&scale);
	SparkDeviceFree(&post);
	SparkDeviceFree(&mixed);
	SparkDeviceFree(&output);
}

static void TestHcCombKernels(uint32_t rows, uint32_t lagged)
{
	enum { STREAMS = 4u, WIDTH = 4096u, THREADS = 256u, MIXES = 24u, ITERATIONS = 20u };
	const uint32_t flat = STREAMS * WIDTH, terms = flat / THREADS + 5u + THREADS / 32u;
	const double norm_epsilon = 1e-5, hc_epsilon = 1e-6;
	SparkDeviceBuffer streams, fn, base, scale, post, comb, mixed, output, mean, pre_state;
	uint16_t *sv = (uint16_t *)Shared(&streams,(uint64_t)rows * flat * 2u,"hc comb streams");
	float *fv = (float *)Shared(&fn,(uint64_t)MIXES * flat * sizeof(float),"hc comb fn");
	float *bv = (float *)Shared(&base,MIXES * sizeof(float),"hc comb base");
	float *cv = (float *)Shared(&scale,3u * sizeof(float),"hc comb scale");
	float *pv = (float *)Shared(&post,(uint64_t)rows * STREAMS * sizeof(float),"hc comb post");
	float *kv = (float *)Shared(&comb,(uint64_t)rows * STREAMS * STREAMS * sizeof(float),"hc comb comb");
	uint16_t *mv = (uint16_t *)Shared(&mixed,(uint64_t)rows * WIDTH * 2u,"hc comb mixed");
	uint16_t *ov = (uint16_t *)Shared(&output,(uint64_t)rows * WIDTH * 2u,"hc comb output");
	uint16_t *av = (uint16_t *)Shared(&mean,(uint64_t)rows * WIDTH * 2u,"hc comb mean");
	float *rv = (float *)Shared(&pre_state,(uint64_t)rows * STREAMS * sizeof(float),"hc comb lagged pre");
	float *previous = (float *)malloc((size_t)rows * STREAMS * sizeof(float));
	SparkHcParams params;
	Check clean, corrupted, weight_clean, weight_corrupted;
	char shape[80];
	uint64_t index;
	uint32_t pass, row, s, t, d, m, c, iteration;
	FillBf16(sv,(uint64_t)rows * flat,1.0);
	for ( index = 0u; index < (uint64_t)MIXES * flat; index++ )
		fv[index] = (float)(0.02 * Normal());
	for ( m = 0u; m < MIXES; m++ )
		bv[m] = (float)(0.5 * Normal());
	cv[0] = 0.7f;
	cv[1] = 1.3f;
	cv[2] = 0.9f;
	FillBf16(ov,(uint64_t)rows * WIDTH,1.0);
	for ( index = 0u; lagged != 0u && index < (uint64_t)rows * STREAMS; index++ )
		previous[index] = (float)(0.5 + 0.4 * Normal());
	memset(&params,0,sizeof(params));
	params.rows = rows;
	params.streams = STREAMS;
	params.width = WIDTH;
	params.mixes = MIXES;
	params.norm_epsilon = (float)norm_epsilon;
	params.hc_epsilon = (float)hc_epsilon;
	params.post_magnitude = 2.0f;
	params.iterations = ITERATIONS;
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted, *weight_check = pass == 0u ? &weight_clean : &weight_corrupted;
		const uint64_t poke = (uint64_t)(rows - 1u) * flat + 3u * WIDTH + 555u;
		const uint16_t saved = sv[poke];
		memset(check,0,sizeof(*check));
		memset(weight_check,0,sizeof(*weight_check));
		if ( pass == 1u )
			sv[poke] = ToBf16(Bf16(saved) + (Bf16(saved) >= 0.0f ? -8.0f : 8.0f));
		memcpy(rv,previous,(size_t)rows * STREAMS * sizeof(float));
		if ( !Run(lagged != 0u ? SparkOpsHcSiteLagged(&ops,queue,Whole(&streams),Whole(&fn),Whole(&base),Whole(&scale),Whole(&pre_state),Whole(&post),Whole(&comb),
			Whole(&mixed),&params) : SparkOpsHcSite(&ops,queue,Whole(&streams),Whole(&fn),Whole(&base),Whole(&scale),Whole(&post),Whole(&comb),Whole(&mixed),
			&params),"hc_site") )
			break;
		sv[poke] = saved;
		for ( row = 0u; row < rows; row++ )
		{
			double dot[MIXES], magnitude[MIXES], square = 0.0, mix[MIXES], error[MIXES], weight[STREAMS], cell[16], sums[STREAMS], inverse, worst = 0.0;
			for ( m = 0u; m < MIXES; m++ )
				dot[m] = magnitude[m] = 0.0;
			for ( index = 0u; index < flat; index++ )
			{
				const double x = Bf16(sv[(uint64_t)row * flat + index]);
				for ( m = 0u; m < MIXES; m++ )
				{
					dot[m] += x * fv[(uint64_t)m * flat + index];
					magnitude[m] += fabs(x * fv[(uint64_t)m * flat + index]);
				}
				square += x * x;
			}
			inverse = 1.0 / sqrt(square / flat + norm_epsilon);
			for ( m = 0u; m < MIXES; m++ )
			{
				mix[m] = dot[m] * inverse;
				error[m] = Gamma(terms) * magnitude[m] * inverse + 4.0 * UNIT_F32 * fabs(mix[m]);
			}
			for ( s = 0u; s < STREAMS; s++ )
			{
				const double pre = dot[s] * inverse * cv[0] + bv[s], post_argument = mix[STREAMS + s] * cv[1] + bv[STREAMS + s];
				const double expected = 2.0 * Sigmoid(post_argument);
				weight[s] = Sigmoid(pre) + hc_epsilon;
				Observe(weight_check,pv[(uint64_t)row * STREAMS + s],expected,0.5 * (error[STREAMS + s] * cv[1] + 8.0 * UNIT_F32 * fabs(post_argument)) +
					4.0 * FUNCTION_ERROR * expected);
				if ( lagged != 0u )
					Observe(weight_check,rv[(uint64_t)row * STREAMS + s],weight[s],0.25 * (error[s] * cv[0] + 8.0 * UNIT_F32 * fabs(pre)) +
						4.0 * FUNCTION_ERROR * weight[s]);
			}
			for ( c = 0u; c < 16u; c++ )
			{
				cell[c] = mix[2u * STREAMS + c] * cv[2] + bv[2u * STREAMS + c];
				worst = fmax(worst,error[2u * STREAMS + c] * cv[2] + 8.0 * UNIT_F32 * fabs(cell[c]));
			}
			for ( s = 0u; s < STREAMS; s++ )
			{
				double maximum = -3.0e38, total = 0.0;
				for ( t = 0u; t < STREAMS; t++ )
					maximum = fmax(maximum,cell[s * STREAMS + t]);
				for ( t = 0u; t < STREAMS; t++ )
					total += (cell[s * STREAMS + t] = exp(cell[s * STREAMS + t] - maximum));
				for ( t = 0u; t < STREAMS; t++ )
					cell[s * STREAMS + t] = cell[s * STREAMS + t] / total + hc_epsilon;
			}
			for ( iteration = 0u; iteration < ITERATIONS; iteration++ )
			{
				if ( iteration != 0u )
					for ( s = 0u; s < STREAMS; s++ )
					{
						sums[s] = 0.0;
						for ( t = 0u; t < STREAMS; t++ )
							sums[s] += cell[s * STREAMS + t];
						for ( t = 0u; t < STREAMS; t++ )
							cell[s * STREAMS + t] /= sums[s] + hc_epsilon;
					}
				for ( t = 0u; t < STREAMS; t++ )
				{
					sums[t] = 0.0;
					for ( s = 0u; s < STREAMS; s++ )
						sums[t] += cell[s * STREAMS + t];
				}
				for ( c = 0u; c < 16u; c++ )
					cell[c] /= sums[c % STREAMS] + hc_epsilon;
			}
			for ( c = 0u; c < 16u; c++ )
				Observe(weight_check,kv[(uint64_t)row * 16u + c],cell[c],fabs(cell[c]) * (4.0 * worst + 2.0 * ITERATIONS * 8.0 * UNIT_F32 + 2.0 * FUNCTION_ERROR) + 1e-9);
			for ( d = 0u; d < WIDTH; d++ )
			{
				double y = 0.0, slack = 0.0;
				for ( s = 0u; s < STREAMS; s++ )
				{
					const double x = Bf16(sv[(uint64_t)row * flat + s * WIDTH + d]);
					const double weight_error = lagged != 0u ? 0.0 :
						0.25 * (error[s] * cv[0] + 8.0 * UNIT_F32 * fabs(mix[s] * cv[0] + bv[s])) + 4.0 * FUNCTION_ERROR * weight[s];
					const double collapse = lagged != 0u ? previous[(uint64_t)row * STREAMS + s] : weight[s];
					y += collapse * x;
					slack += fabs(x) * weight_error + Gamma(STREAMS) * fabs(collapse * x);
				}
				Observe(check,Bf16(mv[(uint64_t)row * WIDTH + d]),y,UNIT_BF16 * fabs(y) + slack);
			}
		}
	}
	snprintf(shape,sizeof(shape),"rows %u, 4 streams x 4096, 24 mixes, 20 Sinkhorn iterations",rows);
	Report(lagged != 0u ? "hc_site_lagged" : "hc_site",shape,&clean,&corrupted,lagged != 0u ? "u|y| + gamma_4 sum_s |p_s x_s| with the previous site's pre" :
		"u|y| + sum_s |x_s| dw_s, dw from gamma_(flat/256 + 5 + 8) on the mix dots");
	Report(lagged != 0u ? "hc_site_lagged pre post comb" : "hc_site post comb",shape,&weight_clean,&weight_corrupted,
		"the mix-dot bound through 2 sigmoid and the softmax, Sinkhorn 20 x 8 eps32");
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted;
		uint16_t *before = (uint16_t *)malloc((size_t)rows * flat * 2u);
		const uint64_t poke = (uint64_t)(rows - 1u) * WIDTH + 2222u;
		const uint16_t saved = ov[poke];
		memcpy(before,sv,(size_t)rows * flat * 2u);
		memset(check,0,sizeof(*check));
		if ( pass == 1u )
			ov[poke] = ToBf16(Bf16(saved) + (Bf16(saved) >= 0.0f ? -8.0f : 8.0f));
		if ( !Run(lagged != 0u ? SparkOpsHcPostCombF32(&ops,queue,Whole(&streams),Whole(&post),Whole(&comb),Whole(&output),&params) :
			SparkOpsHcPostComb(&ops,queue,Whole(&streams),Whole(&post),Whole(&comb),Whole(&output),&params),"hc_post_comb") )
		{
			free(before);
			break;
		}
		ov[poke] = saved;
		for ( row = 0u; row < rows; row++ )
			for ( d = 0u; d < WIDTH; d++ )
				for ( t = 0u; t < STREAMS; t++ )
				{
					const float out = Bf16(ov[(uint64_t)row * WIDTH + d]), gain = pv[(uint64_t)row * STREAMS + t];
					float value = 0.0f;
					for ( s = 0u; s < STREAMS; s++ )
					{
						const float weight_st = kv[(uint64_t)row * 16u + s * STREAMS + t];
						value = fmaf(lagged != 0u ? weight_st : (float)RoundBf16(weight_st),Bf16(before[(uint64_t)row * flat + s * WIDTH + d]),value);
					}
					const float y = lagged != 0u ? (float)RoundBf16(fmaf(gain,out,value)) :
						(float)RoundBf16((float)RoundBf16((float)RoundBf16(gain) * out) + (float)RoundBf16(value));
					Observe(check,Bf16(sv[(uint64_t)row * flat + t * WIDTH + d]),y,0.0);
				}
		memcpy(sv,before,(size_t)rows * flat * 2u);
		free(before);
	}
	Report(lagged != 0u ? "hc_post_comb_f32" : "hc_post_comb",shape,&clean,&corrupted,lagged != 0u ?
		"exact: bf16(fma(P, out, sum_s C[s,t] x_s)), the fma chain in stream order, nothing rounded before" :
		"exact: bf16(bf16(bf16(P) out) + bf16(sum_s bf16(C[s,t]) x_s)), the fma chain in stream order");
	for ( pass = 0u; lagged != 0u && pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted;
		const uint64_t poke = (uint64_t)(rows - 1u) * STREAMS + 2u;
		memset(check,0,sizeof(*check));
		memcpy(rv,previous,(size_t)rows * STREAMS * sizeof(float));
		if ( pass == 1u )
			rv[poke] += 0.5f;
		if ( !Run(SparkOpsHcCollapse(&ops,queue,Whole(&streams),Whole(&pre_state),Whole(&mixed),&params),"hc_collapse") )
			break;
		for ( row = 0u; row < rows; row++ )
			for ( d = 0u; d < WIDTH; d++ )
			{
				float total = 0.0f;
				for ( s = 0u; s < STREAMS; s++ )
					total = fmaf(previous[(uint64_t)row * STREAMS + s],Bf16(sv[(uint64_t)row * flat + s * WIDTH + d]),total);
				Observe(check,Bf16(mv[(uint64_t)row * WIDTH + d]),RoundBf16(total),0.0);
			}
	}
	if ( lagged != 0u )
		Report("hc_collapse",shape,&clean,&corrupted,"exact: bf16(sum_s pre_s x_s), the fma chain in stream order");
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted;
		const uint64_t poke = (uint64_t)(rows - 1u) * flat + WIDTH + 99u;
		const uint16_t saved = sv[poke];
		memset(check,0,sizeof(*check));
		if ( pass == 1u )
			sv[poke] = ToBf16(Bf16(saved) + (Bf16(saved) >= 0.0f ? -8.0f : 8.0f));
		if ( !Run(SparkOpsStreamMean(&ops,queue,Whole(&streams),Whole(&mean),&params),"stream_mean") )
			break;
		sv[poke] = saved;
		for ( row = 0u; row < rows; row++ )
			for ( d = 0u; d < WIDTH; d++ )
			{
				float total = 0.0f;
				for ( s = 0u; s < STREAMS; s++ )
					total += Bf16(sv[(uint64_t)row * flat + s * WIDTH + d]);
				Observe(check,Bf16(av[(uint64_t)row * WIDTH + d]),RoundBf16(total / 4.0f),0.0);
			}
	}
	Report("stream_mean",shape,&clean,&corrupted,"exact: bf16(sum_s x_s / 4) in stream order");
	SparkDeviceFree(&streams);
	SparkDeviceFree(&fn);
	SparkDeviceFree(&base);
	SparkDeviceFree(&scale);
	SparkDeviceFree(&post);
	SparkDeviceFree(&comb);
	SparkDeviceFree(&mixed);
	SparkDeviceFree(&output);
	SparkDeviceFree(&mean);
	SparkDeviceFree(&pre_state);
	free(previous);
}

static void TestHyperKernels(uint32_t rows)
{
	enum { STREAMS = 4u, WIDTH = 2560u, LOW = 320u, TOTAL = STREAMS * WIDTH };
	static const double factors[3] = { 1.0 - 2.0 * FUNCTION_ERROR, 1.0, 1.0 + 2.0 * FUNCTION_ERROR };
	SparkDeviceBuffer hidden, streams, gain, normed, low, up, mixed, inject_weight, inject, output, key, query, value, gated, conv;
	uint16_t *hv = (uint16_t *)Shared(&hidden,(uint64_t)rows * WIDTH * 2u,"hyper hidden");
	uint16_t *sv = (uint16_t *)Shared(&streams,(uint64_t)rows * TOTAL * 2u,"hyper streams");
	float *gv = (float *)Shared(&gain,TOTAL * sizeof(float),"hyper group gain");
	uint16_t *nv = (uint16_t *)Shared(&normed,(uint64_t)rows * TOTAL * 2u,"hyper normed");
	uint16_t *lv = (uint16_t *)Shared(&low,(uint64_t)rows * LOW * 2u,"hyper low rank");
	uint16_t *uv = (uint16_t *)Shared(&up,(uint64_t)rows * TOTAL * 2u,"hyper up");
	uint16_t *mv = (uint16_t *)Shared(&mixed,(uint64_t)rows * WIDTH * 2u,"hyper mixed");
	uint16_t *wv = (uint16_t *)Shared(&inject_weight,(uint64_t)STREAMS * TOTAL * 2u,"hyper inject weight");
	float *iv = (float *)Shared(&inject,(uint64_t)rows * STREAMS * sizeof(float),"hyper inject");
	uint16_t *ov = (uint16_t *)Shared(&output,(uint64_t)rows * WIDTH * 2u,"hyper sublayer output");
	uint16_t *kv = (uint16_t *)Shared(&key,(uint64_t)rows * TOTAL * 2u,"hyper key");
	uint16_t *qv = (uint16_t *)Shared(&query,(uint64_t)rows * TOTAL * 2u,"hyper query");
	uint16_t *vv = (uint16_t *)Shared(&value,(uint64_t)rows * WIDTH * 2u,"hyper value");
	uint16_t *xv = (uint16_t *)Shared(&gated,(uint64_t)rows * TOTAL * 2u,"hyper gated");
	uint16_t *cv = (uint16_t *)Shared(&conv,(uint64_t)rows * TOTAL * 2u,"hyper conv");
	uint16_t *original = (uint16_t *)malloc((uint64_t)rows * TOTAL * 2u);
	float inject_values[64];
	SparkHyperParams hyper;
	Check clean, corrupted;
	char shape[64];
	uint32_t pass, row, stream, i;
	if ( original == 0 || rows * STREAMS > 64u )
	{
		printf("FAIL hyper: test buffers\n");
		failures++;
		return;
	}
	FillBf16(hv,(uint64_t)rows * WIDTH,1.0);
	FillBf16(nv,(uint64_t)rows * TOTAL,1.0);
	FillBf16(uv,(uint64_t)rows * TOTAL,2.0);
	FillBf16(wv,(uint64_t)STREAMS * TOTAL,0.02);
	FillBf16(ov,(uint64_t)rows * WIDTH,1.0);
	FillBf16(kv,(uint64_t)rows * TOTAL,1.0);
	FillBf16(qv,(uint64_t)rows * TOTAL,1.0);
	FillBf16(vv,(uint64_t)rows * WIDTH,1.0);
	FillBf16(xv,(uint64_t)rows * TOTAL,1.0);
	FillBf16(cv,(uint64_t)rows * TOTAL,1.0);
	for ( i = 0u; i < TOTAL; i++ )
		gv[i] = (float)(1.0 + 0.1 * Normal());
	for ( i = 0u; i < rows * STREAMS; i++ )
		inject_values[i] = (float)(2.0 * Uniform());
	memset(&hyper,0,sizeof(hyper));
	hyper.rows = rows;
	hyper.streams = STREAMS;
	hyper.width = WIDTH;
	hyper.epsilon = 1e-6f;
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted;
		const uint16_t saved = hv[(uint64_t)(rows - 1u) * WIDTH + 5u];
		memset(check,0,sizeof(*check));
		if ( pass == 1u )
			hv[(uint64_t)(rows - 1u) * WIDTH + 5u] = ToBf16(Bf16(saved) + 1.0f);
		if ( !Run(SparkOpsHyperExpand(&ops,queue,Whole(&hidden),Whole(&streams),&hyper),"hyper_expand") )
			break;
		hv[(uint64_t)(rows - 1u) * WIDTH + 5u] = saved;
		for ( row = 0u; row < rows; row++ )
			for ( i = 0u; i < TOTAL; i++ )
				Observe(check,Bf16(sv[(uint64_t)row * TOTAL + i]),Bf16(hv[(uint64_t)row * WIDTH + i % WIDTH]),0.0);
	}
	snprintf(shape,sizeof(shape),"rows %u, 4 streams x 2560",rows);
	Report("hyper_expand",shape,&clean,&corrupted,"exact copy into every stream");
	FillBf16(sv,(uint64_t)rows * TOTAL,1.5);
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted;
		const uint16_t saved = sv[(uint64_t)(rows - 1u) * TOTAL + 3u * WIDTH + 9u];
		memset(check,0,sizeof(*check));
		if ( pass == 1u )
			sv[(uint64_t)(rows - 1u) * TOTAL + 3u * WIDTH + 9u] = ToBf16(Bf16(saved) * -4.0f);
		if ( !Run(SparkOpsGroupRmsNorm(&ops,queue,Whole(&streams),Whole(&gain),Whole(&normed),&hyper),"group_rmsnorm") )
			break;
		sv[(uint64_t)(rows - 1u) * TOTAL + 3u * WIDTH + 9u] = saved;
		for ( row = 0u; row < rows; row++ )
			for ( stream = 0u; stream < STREAMS; stream++ )
			{
				const uint16_t *x = sv + (uint64_t)row * TOTAL + stream * WIDTH;
				double square = 0.0;
				for ( i = 0u; i < WIDTH; i++ )
					square += (double)Bf16(x[i]) * Bf16(x[i]);
				const double scale = 1.0 / sqrt(square / WIDTH + 1e-6);
				for ( i = 0u; i < WIDTH; i++ )
				{
					const double exact = Bf16(x[i]) * scale * gv[stream * WIDTH + i];
					Observe(check,Bf16(nv[(uint64_t)row * TOTAL + stream * WIDTH + i]),RoundBf16(exact),
						FlipSlack(exact,Gamma(WIDTH) + FUNCTION_ERROR + 3.0 * UNIT_F32));
				}
			}
	}
	snprintf(shape,sizeof(shape),"rows %u, 4 groups x 2560, f32 gain",rows);
	Report("group_rmsnorm",shape,&clean,&corrupted,"bf16(x s w): flip slack of the one rounding");
	FillBf16(lv,(uint64_t)rows * LOW,4.0);
	memcpy(original,lv,(size_t)rows * LOW * 2u);
	hyper.width = LOW;
	hyper.streams = 1u;
	hyper.divisor = 4.0f;
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted;
		memset(check,0,sizeof(*check));
		memcpy(lv,original,(size_t)rows * LOW * 2u);
		if ( pass == 1u )
			lv[(uint64_t)(rows - 1u) * LOW + 17u] = ToBf16(Bf16(lv[(uint64_t)(rows - 1u) * LOW + 17u]) + 2.0f);
		if ( !Run(SparkOpsHyperGate(&ops,queue,Whole(&low),&hyper),"hyper_gate") )
			break;
		for ( i = 0u; i < rows * LOW; i++ )
		{
			const double expected = HyperGate(Bf16(original[i]),1.0);
			double tolerance = 0.0;
			for ( uint32_t f = 0u; f < 3u; f++ )
				tolerance = fmax(tolerance,fabs(HyperGate(Bf16(original[i]),factors[f]) - expected));
			Observe(check,Bf16(lv[i]),expected,tolerance);
		}
	}
	snprintf(shape,sizeof(shape),"rows %u x 320, divisor 4",rows);
	Report("hyper_gate",shape,&clean,&corrupted,"v = bf16(x / 4), bf16(v sigmoid(v)): exp to 2*16 eps32");
	hyper.width = WIDTH;
	hyper.streams = STREAMS;
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted;
		const uint16_t saved = uv[(uint64_t)(rows - 1u) * TOTAL + 2u * WIDTH + 33u];
		memset(check,0,sizeof(*check));
		if ( pass == 1u )
			uv[(uint64_t)(rows - 1u) * TOTAL + 2u * WIDTH + 33u] = ToBf16(Bf16(saved) - 6.0f);
		if ( !Run(SparkOpsHyperMix(&ops,queue,Whole(&up),Whole(&normed),Whole(&mixed),&hyper),"hyper_mix") )
			break;
		uv[(uint64_t)(rows - 1u) * TOTAL + 2u * WIDTH + 33u] = saved;
		for ( row = 0u; row < rows; row++ )
			for ( i = 0u; i < WIDTH; i++ )
			{
				float total = 0.0f, low_total = 0.0f, high_total = 0.0f;
				for ( stream = 0u; stream < STREAMS; stream++ )
				{
					const uint64_t at = (uint64_t)row * TOTAL + stream * WIDTH + i;
					const double n = Bf16(nv[at]), sigma = Sigmoid(Bf16(uv[at]));
					double lowest = INFINITY, highest = -INFINITY;
					for ( uint32_t f = 0u; f < 3u; f++ )
					{
						const double term = RoundBf16(RoundBf16(sigma * factors[f]) * n);
						lowest = fmin(lowest,term);
						highest = fmax(highest,term);
					}
					total += (float)RoundBf16(RoundBf16(sigma) * n);
					low_total += (float)lowest;
					high_total += (float)highest;
				}
				const double expected = RoundBf16(total / 4.0f);
				Observe(check,Bf16(mv[(uint64_t)row * WIDTH + i]),expected,
					fmax(fabs(RoundBf16(low_total / 4.0f) - expected),fabs(RoundBf16(high_total / 4.0f) - expected)));
			}
	}
	snprintf(shape,sizeof(shape),"rows %u, 4 streams x 2560",rows);
	Report("hyper_mix",shape,&clean,&corrupted,"bf16(sum bf16(bf16(sigmoid(u)) n) / 4) in stream order: sigmoid to 2*16 eps32");
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted;
		const uint16_t saved = wv[2u * TOTAL + 100u];
		memset(check,0,sizeof(*check));
		if ( pass == 1u )
			wv[2u * TOTAL + 100u] = ToBf16(Bf16(saved) + 50.0f);
		if ( !Run(SparkOpsHyperInjectWeights(&ops,queue,Whole(&normed),Whole(&inject_weight),Whole(&inject),&hyper),"hyper_inject_weights") )
			break;
		wv[2u * TOTAL + 100u] = saved;
		for ( row = 0u; row < rows; row++ )
			for ( stream = 0u; stream < STREAMS; stream++ )
			{
				double sum = 0.0, magnitude = 0.0, tolerance = 0.0;
				for ( i = 0u; i < TOTAL; i++ )
				{
					const double product = (double)Bf16(nv[(uint64_t)row * TOTAL + i]) * Bf16(wv[(uint64_t)stream * TOTAL + i]);
					sum += product;
					magnitude += fabs(product);
				}
				const double bound = Gamma(TOTAL) * magnitude, expected = HyperInjectWeight(RoundBf16(sum),1.0);
				for ( uint32_t edge = 0u; edge < 3u; edge++ )
					for ( uint32_t f = 0u; f < 3u; f++ )
						tolerance = fmax(tolerance,fabs(HyperInjectWeight(RoundBf16(sum + ((double)edge - 1.0) * bound),factors[f]) - expected));
				Observe(check,iv[row * STREAMS + stream],expected,tolerance);
			}
	}
	snprintf(shape,sizeof(shape),"rows %u, 4 x 10240 dot",rows);
	Report("hyper_inject_weights",shape,&clean,&corrupted,"bf16(2 bf16(sigmoid(bf16(bf16(n.w) / 4)))): sum to gamma(10240), sigmoid 2*16 eps32");
	for ( i = 0u; i < rows * STREAMS; i++ )
		iv[i] = inject_values[i];
	FillBf16(sv,(uint64_t)rows * TOTAL,1.0);
	memcpy(original,sv,(size_t)rows * TOTAL * 2u);
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted;
		memset(check,0,sizeof(*check));
		memcpy(sv,original,(size_t)rows * TOTAL * 2u);
		if ( pass == 1u )
			iv[rows * STREAMS - 1u] = inject_values[rows * STREAMS - 1u] + 1.0f;
		if ( !Run(SparkOpsHyperInject(&ops,queue,Whole(&streams),Whole(&output),Whole(&inject),&hyper),"hyper_inject") )
			break;
		iv[rows * STREAMS - 1u] = inject_values[rows * STREAMS - 1u];
		for ( row = 0u; row < rows; row++ )
			for ( i = 0u; i < TOTAL; i++ )
			{
				const float injected = (float)RoundBf16(Bf16(ov[(uint64_t)row * WIDTH + i % WIDTH]) * inject_values[row * STREAMS + i / WIDTH]);
				Observe(check,Bf16(sv[(uint64_t)row * TOTAL + i]),Bf16(ToBf16(Bf16(original[(uint64_t)row * TOTAL + i]) + injected)),0.0);
			}
	}
	snprintf(shape,sizeof(shape),"rows %u, 4 streams x 2560",rows);
	Report("hyper_inject",shape,&clean,&corrupted,"exact: bf16(r + bf16(out w))");
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted;
		const uint16_t saved = qv[(uint64_t)(rows - 1u) * TOTAL + WIDTH + 7u];
		memset(check,0,sizeof(*check));
		if ( pass == 1u )
			qv[(uint64_t)(rows - 1u) * TOTAL + WIDTH + 7u] = ToBf16(Bf16(saved) + 300.0f);
		if ( !Run(SparkOpsHyperKeyGate(&ops,queue,Whole(&key),Whole(&query),Whole(&value),Whole(&gated),&hyper),"hyper_key_gate") )
			break;
		qv[(uint64_t)(rows - 1u) * TOTAL + WIDTH + 7u] = saved;
		for ( row = 0u; row < rows; row++ )
			for ( stream = 0u; stream < STREAMS; stream++ )
			{
				const uint64_t base = (uint64_t)row * TOTAL + stream * WIDTH;
				double sum = 0.0, magnitude = 0.0, gates[9];
				for ( i = 0u; i < WIDTH; i++ )
				{
					const double product = RoundBf16((double)Bf16(kv[base + i]) * Bf16(qv[base + i]));
					sum += product;
					magnitude += fabs(product);
				}
				const double bound = Gamma(WIDTH) * magnitude, gate = HyperKeyGate(sum,1.0);
				for ( uint32_t edge = 0u; edge < 3u; edge++ )
					for ( uint32_t f = 0u; f < 3u; f++ )
						gates[edge * 3u + f] = HyperKeyGate(sum + ((double)edge - 1.0) * bound,factors[f]);
				for ( i = 0u; i < WIDTH; i++ )
				{
					const double v = Bf16(vv[(uint64_t)row * WIDTH + i]), expected = RoundBf16(gate * v);
					double tolerance = 0.0;
					for ( uint32_t g = 0u; g < 9u; g++ )
						tolerance = fmax(tolerance,fabs(RoundBf16(gates[g] * v) - expected));
					Observe(check,Bf16(xv[base + i]),expected,tolerance);
				}
			}
	}
	snprintf(shape,sizeof(shape),"rows %u, 4 streams x 2560",rows);
	Report("hyper_key_gate",shape,&clean,&corrupted,"bf16(gate v), gate from bf16(sum bf16(k q)): sum to gamma(2560), sigmoid 2*16 eps32");
	FillBf16(cv,(uint64_t)rows * TOTAL,1.0);
	memcpy(original,sv,(size_t)rows * TOTAL * 2u);
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted;
		const uint16_t saved = cv[(uint64_t)(rows - 1u) * TOTAL + 21u];
		memset(check,0,sizeof(*check));
		memcpy(sv,original,(size_t)rows * TOTAL * 2u);
		if ( pass == 1u )
			cv[(uint64_t)(rows - 1u) * TOTAL + 21u] = ToBf16(Bf16(saved) + 3.0f);
		if ( !Run(SparkOpsHyperAdd(&ops,queue,Whole(&streams),Whole(&gated),Whole(&conv),&hyper),"hyper_add") )
			break;
		cv[(uint64_t)(rows - 1u) * TOTAL + 21u] = saved;
		for ( i = 0u; i < rows * TOTAL; i++ )
		{
			const float added = (float)RoundBf16(Bf16(xv[i]) + Bf16(cv[i]));
			Observe(check,Bf16(sv[i]),Bf16(ToBf16(Bf16(original[i]) + added)),0.0);
		}
	}
	snprintf(shape,sizeof(shape),"rows %u, 4 streams x 2560",rows);
	Report("hyper_add",shape,&clean,&corrupted,"exact: bf16(r + bf16(g + c))");
	free(original);
	SparkDeviceFree(&hidden);
	SparkDeviceFree(&streams);
	SparkDeviceFree(&gain);
	SparkDeviceFree(&normed);
	SparkDeviceFree(&low);
	SparkDeviceFree(&up);
	SparkDeviceFree(&mixed);
	SparkDeviceFree(&inject_weight);
	SparkDeviceFree(&inject);
	SparkDeviceFree(&output);
	SparkDeviceFree(&key);
	SparkDeviceFree(&query);
	SparkDeviceFree(&value);
	SparkDeviceFree(&gated);
	SparkDeviceFree(&conv);
}

static void TestBranchNorms(uint32_t rows, uint32_t branches)
{
	enum { DIM = 2816u };
	SparkDeviceBuffer hidden, first, second, weights, scalar, routed;
	uint16_t *h = (uint16_t *)Shared(&hidden,(uint64_t)rows * DIM * sizeof(uint16_t),"branch hidden");
	uint16_t *a = (uint16_t *)Shared(&first,(uint64_t)rows * DIM * sizeof(uint16_t),"branch first");
	uint16_t *b = (uint16_t *)Shared(&second,(uint64_t)rows * DIM * sizeof(uint16_t),"branch second");
	float *wv = (float *)Shared(&weights,3u * DIM * sizeof(float),"branch weights");
	float *sc = (float *)Shared(&scalar,sizeof(float),"branch scalar");
	uint16_t *r = (uint16_t *)Shared(&routed,(uint64_t)rows * DIM * sizeof(uint16_t),"routed input");
	uint16_t *saved = (uint16_t *)malloc((uint64_t)rows * DIM * sizeof(uint16_t));
	SparkTensor w1 = SparkTensorSlice(Whole(&weights),0u,DIM * sizeof(float)), w2 = SparkTensorSlice(Whole(&weights),DIM * sizeof(float),DIM * sizeof(float));
	SparkTensor wo = SparkTensorSlice(Whole(&weights),2u * DIM * sizeof(float),DIM * sizeof(float)), sct = Whole(&scalar), bt = Whole(&second);
	SparkBranchNormParams params;
	Check clean, corrupted;
	char shape[64];
	uint32_t pass, row, i;
	FillBf16(h,(uint64_t)rows * DIM,1.0);
	FillBf16(a,(uint64_t)rows * DIM,3.0);
	FillBf16(b,(uint64_t)rows * DIM,0.5);
	for ( i = 0u; i < 3u * DIM; i++ )
		wv[i] = (float)(0.5 + Uniform());
	sc[0] = 0.8125f;
	memcpy(saved,h,(uint64_t)rows * DIM * sizeof(uint16_t));
	memset(&params,0,sizeof(params));
	params.rows = rows;
	params.dimension = DIM;
	params.branch_stride = params.hidden_stride = DIM;
	params.branches = branches;
	params.has_scalar = branches == 2u ? 1u : 0u;
	params.epsilon = 1e-6f;
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted;
		const uint64_t poke = (uint64_t)(rows - 1u) * DIM + 1000u;
		const uint16_t keep = a[poke];
		memset(check,0,sizeof(*check));
		memcpy(h,saved,(uint64_t)rows * DIM * sizeof(uint16_t));
		if ( pass == 1u )
			a[poke] = ToBf16(Bf16(keep) + 8.0f);
		if ( !Run(SparkOpsRmsNormBranches(&ops,queue,Whole(&hidden),Whole(&first),branches == 2u ? &bt : 0,branches == 2u ? &w1 : 0,branches == 2u ? &w2 : 0,wo,
			branches == 2u ? &sct : 0,&params),"rmsnorm_branches") )
			break;
		a[poke] = keep;
		for ( row = 0u; row < rows; row++ )
		{
			double sa = 0.0, sb = 0.0, sc2 = 0.0, combined[DIM], slack[DIM];
			for ( i = 0u; i < DIM; i++ )
			{
				sa += (double)Bf16(a[row * DIM + i]) * Bf16(a[row * DIM + i]);
				sb += (double)Bf16(b[row * DIM + i]) * Bf16(b[row * DIM + i]);
			}
			sa = 1.0 / sqrt(sa / DIM + 1e-6);
			sb = 1.0 / sqrt(sb / DIM + 1e-6);
			for ( i = 0u; i < DIM; i++ )
			{
				const double x = Bf16(a[row * DIM + i]) * sa * (branches == 2u ? wv[i] : wv[2u * DIM + i]);
				if ( branches == 2u )
				{
					const double z = Bf16(b[row * DIM + i]) * sb * wv[DIM + i];
					combined[i] = RoundBf16(RoundBf16(x) + RoundBf16(z));
					slack[i] = UNIT_BF16 * (fabs(x) + fabs(z) + fabs(combined[i]));
				}
				else
				{
					combined[i] = RoundBf16(x);
					slack[i] = FlipSlack(x,Gamma(DIM) + FUNCTION_ERROR + 3.0 * UNIT_F32);
				}
				sc2 += combined[i] * combined[i];
			}
			sc2 = 1.0 / sqrt(sc2 / DIM + 1e-6);
			for ( i = 0u; i < DIM; i++ )
			{
				const double normed = branches == 2u ? RoundBf16(combined[i] * sc2 * wv[2u * DIM + i]) : combined[i];
				const double added = RoundBf16(Bf16(saved[row * DIM + i]) + normed), y = branches == 2u ? added * sc[0] : added;
				const double tolerance = UNIT_BF16 * (fabs(y) + fabs(added) + fabs(normed)) + (slack[i] + UNIT_BF16 * fabs(normed)) * (branches == 2u ? 2.0 : 1.0);
				Observe(check,Bf16(h[row * DIM + i]),y,tolerance);
			}
		}
	}
	snprintf(shape,sizeof(shape),"rows %u, %u branch%s x 2816",rows,branches,branches == 2u ? "es, layer scalar" : "");
	Report("rmsnorm_branches",shape,&clean,&corrupted,"u (|y| + |sum| + |normed|) + the flip slack of each branch's bf16 rounding");
	{
		SparkBranchNormParams scaled = params;
		scaled.output_scale = (float)(1.0 / sqrt((double)DIM));
		for ( pass = 0u; pass < 2u; pass++ )
		{
			Check *check = pass == 0u ? &clean : &corrupted;
			const uint64_t poke = (uint64_t)(rows - 1u) * DIM + 2000u;
			const uint16_t keep = a[poke];
			memset(check,0,sizeof(*check));
			if ( pass == 1u )
				a[poke] = ToBf16(Bf16(keep) + 8.0f);
			if ( !Run(SparkOpsRmsNormScaled(&ops,queue,Whole(&first),wo,Whole(&routed),&scaled),"rmsnorm_scaled") )
				break;
			a[poke] = keep;
			for ( row = 0u; row < rows; row++ )
			{
				double square = 0.0;
				for ( i = 0u; i < DIM; i++ )
					square += (double)Bf16(a[row * DIM + i]) * Bf16(a[row * DIM + i]);
				square = 1.0 / sqrt(square / DIM + 1e-6);
				for ( i = 0u; i < DIM; i++ )
				{
					const double normed = RoundBf16(Bf16(a[row * DIM + i]) * square), gained = RoundBf16(normed * wv[2u * DIM + i]);
					const double y = gained * scaled.output_scale;
					Observe(check,Bf16(r[row * DIM + i]),y,UNIT_BF16 * (fabs(y) + 2.0 * fabs(gained) * scaled.output_scale) +
						fabs(wv[2u * DIM + i]) * scaled.output_scale * FlipSlack(Bf16(a[row * DIM + i]) * square,Gamma(DIM) + FUNCTION_ERROR + 3.0 * UNIT_F32));
				}
			}
		}
		snprintf(shape,sizeof(shape),"rows %u x 2816, weightless norm, scale, 1/sqrt(2816)",rows);
		Report("rmsnorm_scaled",shape,&clean,&corrupted,"u (|y| + 2|gained| c) + |w| c flip slack of the normed rounding");
	}
	if ( branches == 1u )
	{
		SparkBranchNormParams depth = params;
		depth.output_scale = 0.5f;
		for ( pass = 0u; pass < 2u; pass++ )
		{
			Check *check = pass == 0u ? &clean : &corrupted;
			const uint64_t poke = (uint64_t)(rows - 1u) * DIM + 1500u;
			const uint16_t keep = a[poke];
			memset(check,0,sizeof(*check));
			memcpy(h,saved,(uint64_t)rows * DIM * sizeof(uint16_t));
			if ( pass == 1u )
				a[poke] = ToBf16(Bf16(keep) + 8.0f);
			if ( !Run(SparkOpsRmsNormBranches(&ops,queue,Whole(&hidden),Whole(&first),0,0,0,wo,0,&depth),"rmsnorm_branches_scaled") )
				break;
			a[poke] = keep;
			for ( row = 0u; row < rows; row++ )
			{
				double sa = 0.0;
				for ( i = 0u; i < DIM; i++ )
					sa += (double)Bf16(a[row * DIM + i]) * Bf16(a[row * DIM + i]);
				sa = 1.0 / sqrt(sa / DIM + 1e-6);
				for ( i = 0u; i < DIM; i++ )
				{
					const double x = Bf16(a[row * DIM + i]) * sa * wv[2u * DIM + i];
					const double normed = RoundBf16(x);
					const double y = RoundBf16(Bf16(saved[row * DIM + i]) + normed * depth.output_scale);
					const double slack = FlipSlack(x,Gamma(DIM) + FUNCTION_ERROR + 3.0 * UNIT_F32) * depth.output_scale;
					Observe(check,Bf16(h[row * DIM + i]),y,UNIT_BF16 * (fabs(y) + fabs(normed) * depth.output_scale) + slack);
				}
			}
		}
		snprintf(shape,sizeof(shape),"rows %u, 1 branch x 2816, output_scale=0.5",rows);
		Report("rmsnorm_branches_scaled",shape,&clean,&corrupted,"u(|y| + 0.5|normed|) + 0.5 flip slack");
	}
	free(saved);
	SparkDeviceFree(&hidden);
	SparkDeviceFree(&first);
	SparkDeviceFree(&second);
	SparkDeviceFree(&weights);
	SparkDeviceFree(&scalar);
	SparkDeviceFree(&routed);
}

static void TestPosHeadScaleAndLayerNorm(void)
{
	enum { ROWS = 4u, HEADS = 4u, HDIM = 32u, DIM = HEADS * HDIM };
	SparkDeviceBuffer val_b, sc_b, bi_b, pos_b, in_b, w_b, b_b, out_b;
	uint16_t *v = (uint16_t *)Shared(&val_b,(uint64_t)ROWS * DIM * 2u,"phs val");
	float *sc = (float *)Shared(&sc_b,HEADS * 4u,"phs sc");
	float *bi = (float *)Shared(&bi_b,HEADS * 4u,"phs bi");
	uint32_t *pos = (uint32_t *)Shared(&pos_b,ROWS * 4u,"phs pos");
	uint16_t *in = (uint16_t *)Shared(&in_b,(uint64_t)ROWS * DIM * 2u,"ln in");
	uint16_t *w = (uint16_t *)Shared(&w_b,DIM * 2u,"ln w");
	uint16_t *b = (uint16_t *)Shared(&b_b,DIM * 2u,"ln b");
	uint16_t *out = (uint16_t *)Shared(&out_b,(uint64_t)ROWS * DIM * 2u,"ln out");
	uint16_t *orig = (uint16_t *)malloc((size_t)ROWS * DIM * 2u);
	SparkPosHeadScaleParams sp = { ROWS, HEADS, HDIM, DIM, 0u, 0u, 0u, 0u };
	SparkNormParams np = { ROWS, DIM, DIM, DIM, 0u, 0u, 1e-5f, 0u, 0u };
	Check clean, corrupted;
	uint32_t pass, r, h, i;
	FillBf16(orig,(uint64_t)ROWS * DIM,2.0);
	FillBf16(in,(uint64_t)ROWS * DIM,2.0);
	FillBf16(w,DIM,1.0);
	FillBf16(b,DIM,0.5);
	for ( h = 0u; h < HEADS; h++ ) { sc[h] = 0.25f + 0.1f * (float)h; bi[h] = 0.8f + 0.15f * (float)h; }
	pos[0] = 0u; pos[1] = 17u; pos[2] = 511u; pos[3] = 4095u;
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted;
		const float keep_s = sc[HEADS - 1u];
		memset(check,0,sizeof(*check));
		memcpy(v,orig,(size_t)ROWS * DIM * 2u);
		if ( pass == 1u ) sc[HEADS - 1u] = keep_s + 3.0f;
		{
			SparkTensor bt = Whole(&bi_b);
			if ( !Run(SparkOpsHeadScale(&ops,queue,Whole(&val_b),Whole(&sc_b),&bt,Whole(&pos_b),&sp),"pos_head_scale") ) break;
		}
		sc[HEADS - 1u] = keep_s;
		for ( r = 0u; r < ROWS; r++ )
			for ( h = 0u; h < HEADS; h++ )
			{
				const double fac = (double)sc[h] * log((double)(pos[r] + 1u)) + (double)bi[h];
				for ( i = 0u; i < HDIM; i++ )
				{
					const uint64_t at = (uint64_t)r * DIM + h * HDIM + i;
					const double expected = (double)Bf16(orig[at]) * fac;
					Observe(check,Bf16(v[at]),expected,fabs(expected) * (2.0 * UNIT_BF16) + 1e-5);
				}
			}
	}
	Report("pos_head_scale","4 rows, 4 heads x 32, log(pos+1) scale + bias",&clean,&corrupted,"bf16(v * (s*log(pos+1) + b))");
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted;
		const uint16_t keep_b = b[DIM - 1u];
		memset(check,0,sizeof(*check));
		if ( pass == 1u ) b[DIM - 1u] = ToBf16(Bf16(keep_b) + 4.0f);
		{
			SparkTensor bt = Whole(&b_b);
			if ( !Run(SparkOpsLayerNorm(&ops,queue,Whole(&in_b),Whole(&w_b),&bt,Whole(&out_b),&np),"layernorm_bf16") ) break;
		}
		b[DIM - 1u] = keep_b;
		for ( r = 0u; r < ROWS; r++ )
		{
			double sum = 0.0, sq = 0.0;
			for ( i = 0u; i < DIM; i++ ) sum += Bf16(in[r * DIM + i]);
			const double mean = sum / DIM;
			for ( i = 0u; i < DIM; i++ ) { const double d = Bf16(in[r * DIM + i]) - mean; sq += d * d; }
			const double inv = 1.0 / sqrt(sq / DIM + 1e-5);
			for ( i = 0u; i < DIM; i++ )
			{
				const double expected = ((Bf16(in[r * DIM + i]) - mean) * inv) * Bf16(w[i]) + Bf16(b[i]);
				Observe(check,Bf16(out[r * DIM + i]),expected,fabs(expected) * (2.0 * UNIT_BF16) + 2e-3);
			}
		}
	}
	Report("layernorm_bf16","4 rows x 128, bf16 weight + bias",&clean,&corrupted,"bf16(((x-mean)*rsqrt(var+eps))*w + b)");
	free(orig);
	SparkDeviceFree(&val_b); SparkDeviceFree(&sc_b); SparkDeviceFree(&bi_b); SparkDeviceFree(&pos_b);
	SparkDeviceFree(&in_b); SparkDeviceFree(&w_b); SparkDeviceFree(&b_b); SparkDeviceFree(&out_b);
}

static void TestAffineNorm(void)
{
	enum { ROWS = 3u, DIM = 128u };
	SparkDeviceBuffer in_b, w_b, ab_b, st_b, out_b;
	uint16_t *in = (uint16_t *)Shared(&in_b,(uint64_t)ROWS * DIM * 2u,"an in");
	float *w = (float *)Shared(&w_b,(uint64_t)DIM * 4u,"an w");
	float *ab = (float *)Shared(&ab_b,(uint64_t)2u * DIM * 4u,"an ab");
	float *st = (float *)Shared(&st_b,(uint64_t)ROWS * DIM * 4u,"an st");
	uint16_t *out = (uint16_t *)Shared(&out_b,(uint64_t)ROWS * DIM * 2u,"an out");
	float *orig = (float *)malloc((uint64_t)ROWS * DIM * sizeof(float));
	SparkAffineNormParams mix_p = { .rows = ROWS, .dimension = DIM, .input_stride = DIM, .output_stride = DIM,
		.epsilon = 1e-8f, .gain_offset = 1.0f,
		.flags = SPARK_AFFINE_NORM_PRE_SCALE | SPARK_AFFINE_NORM_HAS_WEIGHT | SPARK_AFFINE_NORM_MIX_F32 };
	SparkAffineNormParams pre_p = { .rows = ROWS, .dimension = DIM, .input_stride = DIM, .output_stride = DIM,
		.epsilon = 1e-5f, .gain_offset = 1.0f,
		.flags = SPARK_AFFINE_NORM_INPUT_F32 | SPARK_AFFINE_NORM_HAS_WEIGHT };
	SparkAffineNormParams cpy_p = { .rows = ROWS, .dimension = DIM, .input_stride = DIM, .output_stride = DIM,
		.flags = SPARK_AFFINE_NORM_NO_NORM | SPARK_AFFINE_NORM_OUT_F32 };
	SparkAffineNormParams add_p = { .rows = ROWS, .dimension = DIM, .input_stride = DIM, .output_stride = DIM,
		.flags = SPARK_AFFINE_NORM_NO_NORM | SPARK_AFFINE_NORM_OUT_F32 | SPARK_AFFINE_NORM_ADD_OUT };
	Check clean, corrupted;
	uint32_t pass, r, i;
	FillBf16(in,(uint64_t)ROWS * DIM,0.8);
	for ( i = 0u; i < DIM; i++ ) w[i] = (float)(Uniform() * 0.3);
	for ( i = 0u; i < 2u * DIM; i++ ) ab[i] = (float)(Uniform() * 0.5);
	for ( i = 0u; i < ROWS * DIM; i++ ) orig[i] = (float)(Uniform() * 0.8);
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted;
		const float keep_w = w[0];
		memset(check,0,sizeof(*check));
		memcpy(st,orig,(uint64_t)ROWS * DIM * sizeof(float));
		if ( pass == 1u ) w[0] = keep_w + 5.0f;
		{
			SparkTensor wt = Whole(&w_b), abt = Whole(&ab_b);
			if ( !Run(SparkOpsAffineNorm(&ops,queue,Whole(&in_b),&wt,&abt,Whole(&st_b),&mix_p),"affine_mix") ) break;
			if ( !Run(SparkOpsAffineNorm(&ops,queue,Whole(&in_b),0,0,Whole(&st_b),&add_p),"affine_add") ) break;
			if ( !Run(SparkOpsAffineNorm(&ops,queue,Whole(&st_b),&wt,0,Whole(&out_b),&pre_p),"affine_pre") ) break;
		}
		w[0] = keep_w;
		for ( r = 0u; r < ROWS; r++ )
		{
			double sq = 0.0, sq2 = 0.0, row_s[DIM];
			for ( i = 0u; i < DIM; i++ ) { const double v = Bf16(in[r * DIM + i]) * (1.0 + w[i]); sq += v * v; }
			const double inv = 1.0 / sqrt(sq / DIM + 1e-8);
			for ( i = 0u; i < DIM; i++ )
			{
				const double xb = Bf16(in[r * DIM + i]);
				const double v = xb * (1.0 + w[i]) * inv;
				row_s[i] = (double)ab[i] * orig[r * DIM + i] + (double)ab[DIM + i] * v + xb;
				sq2 += row_s[i] * row_s[i];
			}
			const double inv2 = 1.0 / sqrt(sq2 / DIM + 1e-5);
			for ( i = 0u; i < DIM; i++ )
			{
				const double expected = row_s[i] * inv2 * (1.0 + w[i]);
				Observe(check,Bf16(out[r * DIM + i]),expected,fabs(expected) * (2.0 * UNIT_BF16) + 2e-3);
			}
		}
	}
	if ( Run(SparkOpsAffineNorm(&ops,queue,Whole(&in_b),0,0,Whole(&st_b),&cpy_p),"affine_cpy") )
		for ( i = 0u; i < ROWS * DIM; i++ ) if ( fabs((double)st[i] - Bf16(in[i])) > 1e-6 ) failures++;
	Report("rmsnorm_affine","3 rows x 128, pre-scale mix_f32 + add_out + copy + f32->bf16",&clean,&corrupted,"affine residual stream + add_out + copy + zero-centered norm");
	free(orig);
	SparkDeviceFree(&in_b); SparkDeviceFree(&w_b); SparkDeviceFree(&ab_b); SparkDeviceFree(&st_b); SparkDeviceFree(&out_b);
}

static void TestSsmScanAndNormGate(void)
{
	enum { SEQS = 2u, ROWS = 5u, HEADS = 4u, HDIM = 8u, NSTATE = 64u, GROUPS = 2u, DIN = HEADS * HDIM,
		LOC_C = DIN + 2u * GROUPS * NSTATE, PROJ_R = 2u * DIN + 2u * GROUPS * NSTATE + HEADS };
	SparkDeviceBuffer st_buf, idx_buf, beg_buf, xbc_buf, proj_buf, a_buf, d_buf, dt_buf, y_buf, nw_buf, out_buf, cw_buf, cb_buf, win_buf;
	float *st = (float *)Shared(&st_buf,(uint64_t)SEQS * HEADS * HDIM * NSTATE * 4u,"ssm state");
	uint32_t *idx = (uint32_t *)Shared(&idx_buf,SEQS * 4u,"ssm idx");
	uint32_t *beg = (uint32_t *)Shared(&beg_buf,(SEQS + 1u) * 4u,"ssm beg");
	(void)Shared(&xbc_buf,(uint64_t)ROWS * PROJ_R * 2u,"ssm xbc");
	uint16_t *proj = (uint16_t *)Shared(&proj_buf,(uint64_t)ROWS * PROJ_R * 2u,"ssm proj");
	float *al = (float *)Shared(&a_buf,HEADS * 4u,"ssm alog");
	float *dv = (float *)Shared(&d_buf,HEADS * 4u,"ssm dskip");
	float *dtb = (float *)Shared(&dt_buf,HEADS * 4u,"ssm dtb");
	(void)Shared(&y_buf,(uint64_t)ROWS * DIN * 4u,"ssm y");
	uint16_t *nw = (uint16_t *)Shared(&nw_buf,DIN * 2u,"ssm nw");
	uint16_t *ov = (uint16_t *)Shared(&out_buf,(uint64_t)ROWS * DIN * 2u,"ssm out");
	uint16_t *cw = (uint16_t *)Shared(&cw_buf,(uint64_t)LOC_C * 4u * 2u,"ssm cw");
	uint16_t *cb = (uint16_t *)Shared(&cb_buf,(uint64_t)LOC_C * 2u,"ssm cb");
	uint16_t *win = (uint16_t *)Shared(&win_buf,(uint64_t)SEQS * LOC_C * 4u * 2u,"ssm win");
	SparkOpsSequences seq;
	SparkConvParams cp;
	SparkSsmParams sp;
	Check clean, corrupted;
	uint32_t pass, s, r, h, d, k, g, c;
	idx[0] = 0u; idx[1] = 1u; beg[0] = 0u; beg[1] = 3u; beg[2] = ROWS;
	FillBf16(proj,(uint64_t)ROWS * PROJ_R,0.5);
	FillBf16(cw,(uint64_t)LOC_C * 4u,0.5);
	FillBf16(cb,(uint64_t)LOC_C,0.25);
	FillBf16(nw,DIN,1.0);
	for ( h = 0u; h < HEADS; h++ ) { al[h] = -0.4f - 0.1f * (float)h; dv[h] = 0.7f + 0.1f * (float)h; dtb[h] = -0.3f + 0.2f * (float)h; }
	memset(&seq,0,sizeof(seq)); seq.state_index = Whole(&idx_buf); seq.row_begin = Whole(&beg_buf); seq.sequences = SEQS; seq.commit = 1u;
	memset(&cp,0,sizeof(cp)); cp.channels = LOC_C; cp.row_stride = PROJ_R; cp.sequences = SEQS; cp.kernel_taps = 4u; cp.commit = 1u; cp.swish_once = 1u;
	memset(&sp,0,sizeof(sp)); sp.rows = ROWS; sp.sequences = SEQS; sp.heads = HEADS; sp.head_dimension = HDIM; sp.state_dimension = NSTATE;
	sp.groups = GROUPS; sp.conv_stride = PROJ_R; sp.proj_stride = PROJ_R; sp.dt_offset = DIN + LOC_C; sp.commit = 1u;
	sp.dt_min = 0.0f; sp.dt_max = 1.0e30f; sp.epsilon = 1e-5f;
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted;
		const uint16_t keep_b = cb[0];
		double ref_st[SEQS * HEADS * HDIM * NSTATE], ref_y[ROWS * DIN], ref_xbc[ROWS * LOC_C];
		memset(check,0,sizeof(*check));
		memset(st,0,(size_t)SEQS * HEADS * HDIM * NSTATE * 4u);
		memset(win,0,(size_t)SEQS * LOC_C * 4u * 2u);
		memset(ref_st,0,sizeof(ref_st));
		if ( pass == 1u ) cb[0] = ToBf16(Bf16(keep_b) + 4.0f);
		{
			SparkTensor cbt = Whole(&cb_buf), pin = SparkTensorSlice(Whole(&proj_buf),(uint64_t)DIN * 2u,Whole(&proj_buf).bytes - (uint64_t)DIN * 2u);
			if ( !Run(SparkOpsCausalConvBiased(&ops,queue,Whole(&win_buf),&seq,pin,Whole(&cw_buf),&cbt,Whole(&xbc_buf),&cp),"ssm_conv") ) break;
		}
		if ( !Run(SparkOpsSsmScan(&ops,queue,Whole(&st_buf),&seq,Whole(&xbc_buf),Whole(&proj_buf),Whole(&a_buf),Whole(&d_buf),Whole(&dt_buf),Whole(&y_buf),&sp),"ssm_scan") ) break;
		if ( !Run(SparkOpsSsmNormGate(&ops,queue,Whole(&y_buf),Whole(&proj_buf),Whole(&nw_buf),Whole(&out_buf),&sp),"ssm_norm_gate") ) break;
		cb[0] = keep_b;
		for ( s = 0u; s < SEQS; s++ )
			for ( c = 0u; c < LOC_C; c++ )
			{
				double taps[4] = { 0.0, 0.0, 0.0, 0.0 };
				for ( r = beg[s]; r < beg[s + 1u]; r++ )
				{
					double sum = Bf16(cb[c]);
					taps[0] = taps[1]; taps[1] = taps[2]; taps[2] = taps[3]; taps[3] = Bf16(proj[(uint64_t)r * PROJ_R + DIN + c]);
					for ( k = 0u; k < 4u; k++ ) sum += taps[k] * Bf16(cw[c * 4u + k]);
					ref_xbc[(uint64_t)r * LOC_C + c] = RoundBf16(sum * Sigmoid(sum));
				}
			}
		for ( s = 0u; s < SEQS; s++ )
			for ( h = 0u; h < HEADS; h++ )
			{
				const uint32_t grp = h / (HEADS / GROUPS), bo = DIN + grp * NSTATE, co = DIN + (GROUPS + grp) * NSTATE;
				const double a_neg = -exp((double)al[h]);
				for ( r = beg[s]; r < beg[s + 1u]; r++ )
				{
					const double z = (double)Bf16(proj[(uint64_t)r * PROJ_R + DIN + LOC_C + h]) + (double)dtb[h];
					const double dt = z > 20.0 ? z : log1p(exp(z)), dA = exp(dt * a_neg);
					for ( d = 0u; d < HDIM; d++ )
					{
						const double xv = ref_xbc[(uint64_t)r * LOC_C + h * HDIM + d];
						double acc = 0.0;
						for ( k = 0u; k < NSTATE; k++ )
						{
							const uint64_t si = (((uint64_t)s * HEADS + h) * HDIM + d) * NSTATE + k;
							ref_st[si] = ref_st[si] * dA + dt * xv * ref_xbc[(uint64_t)r * LOC_C + bo + k];
							acc += ref_st[si] * ref_xbc[(uint64_t)r * LOC_C + co + k];
						}
						ref_y[(uint64_t)r * DIN + h * HDIM + d] = (double)dv[h] * xv + acc;
					}
				}
			}
		for ( r = 0u; r < ROWS; r++ )
			for ( g = 0u; g < GROUPS; g++ )
			{
				const uint32_t gsz = DIN / GROUPS, gb = g * gsz;
				double sq = 0.0, yg[DIN];
				for ( c = 0u; c < gsz; c++ )
				{
					const double zv = Bf16(proj[(uint64_t)r * PROJ_R + gb + c]);
					yg[c] = ref_y[(uint64_t)r * DIN + gb + c] * (zv * Sigmoid(zv));
					sq += yg[c] * yg[c];
				}
				const double inv = 1.0 / sqrt(sq / gsz + 1e-5);
				for ( c = 0u; c < gsz; c++ )
				{
					const double expected = (yg[c] * inv) * Bf16(nw[gb + c]);
					Observe(check,Bf16(ov[(uint64_t)r * DIN + gb + c]),expected,fabs(expected) * (2.0 * UNIT_BF16) + 2e-3);
				}
			}
	}
	Report("ssm_scan_norm_gate","2 seqs, 5 rows, 4 heads x 8, d_state 64, conv bias",&clean,&corrupted,"conv1d+bias+silu -> ssm scan -> silu-gated group rmsnorm");
	SparkDeviceFree(&st_buf); SparkDeviceFree(&idx_buf); SparkDeviceFree(&beg_buf); SparkDeviceFree(&xbc_buf);
	SparkDeviceFree(&proj_buf); SparkDeviceFree(&a_buf); SparkDeviceFree(&d_buf); SparkDeviceFree(&dt_buf);
	SparkDeviceFree(&y_buf); SparkDeviceFree(&nw_buf); SparkDeviceFree(&out_buf); SparkDeviceFree(&cw_buf);
	SparkDeviceFree(&cb_buf); SparkDeviceFree(&win_buf);
}

static void ConvReference(const uint16_t *input, const uint16_t *weight, double *window, uint32_t channels, uint32_t stride, uint32_t first,
	uint32_t count, double *out)
{
	uint32_t row, c, tap;
	for ( c = 0u; c < channels; c++ )
		for ( row = first; row < first + count; row++ )
		{
			float total = 0.0f;
			for ( tap = 0u; tap + 1u < 4u; tap++ )
				window[(uint64_t)c * 4u + tap] = window[(uint64_t)c * 4u + tap + 1u];
			window[(uint64_t)c * 4u + 3u] = Bf16(input[(uint64_t)row * stride + c]);
			for ( tap = 0u; tap < 4u; tap++ )
				total += (float)(window[(uint64_t)c * 4u + tap] * Bf16(weight[c * 4u + tap]));
			out[(uint64_t)row * channels + c] = Silu(RoundBf16(total));
		}
}

static void TestCausalConv(void)
{
	enum { CHANNELS = 10240, STRIDE = 16384, FIRST = 300, SECOND = 5 };
	SparkDeviceBuffer window, index, begin, input, weight, output;
	uint16_t *win = (uint16_t *)Shared(&window,(uint64_t)2u * CHANNELS * 4u * 2u,"conv window");
	uint32_t *slot = (uint32_t *)Shared(&index,4u,"conv slot");
	uint32_t *rb = (uint32_t *)Shared(&begin,8u,"conv begin");
	uint16_t *in = (uint16_t *)Shared(&input,(uint64_t)(FIRST + SECOND) * STRIDE * 2u,"conv input");
	uint16_t *w = (uint16_t *)Shared(&weight,CHANNELS * 4u * 2u,"conv weight");
	uint16_t *out = (uint16_t *)Shared(&output,(uint64_t)(FIRST + SECOND) * STRIDE * 2u,"conv output");
	double *ref_window = (double *)calloc((size_t)CHANNELS * 4u,sizeof(double));
	double *ref = (double *)malloc((size_t)(FIRST + SECOND) * CHANNELS * sizeof(double));
	uint16_t *original = (uint16_t *)malloc((size_t)(FIRST + SECOND) * STRIDE * 2u);
	SparkOpsSequences sequences;
	SparkConvParams params;
	Check clean, corrupted;
	uint32_t pass, row, c;
	FillBf16(in,(uint64_t)(FIRST + SECOND) * STRIDE,1.0);
	FillBf16(w,CHANNELS * 4u,0.5);
	memcpy(original,in,(size_t)(FIRST + SECOND) * STRIDE * 2u);
	memset(&params,0,sizeof(params));
	params.channels = CHANNELS;
	params.row_stride = STRIDE;
	params.sequences = 1u;
	params.kernel_taps = 4u;
	params.commit = 1u;
	memset(&sequences,0,sizeof(sequences));
	sequences.state_index = Whole(&index);
	sequences.row_begin = Whole(&begin);
	sequences.sequences = 1u;
	sequences.commit = 1u;
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted;
		memset(check,0,sizeof(*check));
		memset(win,0,(size_t)2u * CHANNELS * 4u * 2u);
		memset(ref_window,0,(size_t)CHANNELS * 4u * sizeof(double));
		memcpy(in,original,(size_t)(FIRST + SECOND) * STRIDE * 2u);
		if ( pass == 1u )
			in[(uint64_t)(FIRST - 2u) * STRIDE + 999u] = ToBf16(Bf16(original[(uint64_t)(FIRST - 2u) * STRIDE + 999u]) + 3.0f);
		slot[0] = 1u;
		rb[0] = 0u;
		rb[1] = FIRST;
		if ( !Run(SparkOpsCausalConv(&ops,queue,Whole(&window),&sequences,Whole(&input),Whole(&weight),Whole(&input),&params),"causal_conv first") )
			break;
		rb[0] = FIRST;
		rb[1] = FIRST + SECOND;
		if ( !Run(SparkOpsCausalConv(&ops,queue,Whole(&window),&sequences,Whole(&input),Whole(&weight),Whole(&output),&params),"causal_conv second") )
			break;
		ConvReference(original,w,ref_window,CHANNELS,STRIDE,0u,FIRST + SECOND,ref);
		for ( row = 0u; row < FIRST + SECOND; row++ )
			for ( c = 0u; c < CHANNELS; c++ )
			{
				const double y = ref[(uint64_t)row * CHANNELS + c];
				const double got = Bf16((row < FIRST ? in : out)[(uint64_t)row * STRIDE + c]);
				Observe(check,got,y,UNIT_BF16 * fabs(y) + 2.0 * FUNCTION_ERROR * fabs(y));
			}
	}
	Report("causal_conv_silu","10240 channels, 300 rows in place, then 5 more",&clean,&corrupted,
		"u|y| + 2*16 eps32 |y|: the four-tap fp32 sum of exact products is emulated, rounded to bf16, then silu; the window carries over a committed call");
	free(ref_window);
	free(ref);
	free(original);
	SparkDeviceFree(&window);
	SparkDeviceFree(&index);
	SparkDeviceFree(&begin);
	SparkDeviceFree(&input);
	SparkDeviceFree(&weight);
	SparkDeviceFree(&output);
}

static void TestCausalConvDilated(void)
{
	enum { CHANNELS = 10240, TAPS = 4, DILATION = 3, SPAN = (TAPS - 1) * DILATION + 1, FIRST = 7, SECOND = 4, ROWS = FIRST + SECOND };
	SparkDeviceBuffer window, index, begin, input, weight, output;
	uint16_t *win = (uint16_t *)Shared(&window,(uint64_t)CHANNELS * SPAN * 2u,"dilated conv window");
	uint32_t *slot = (uint32_t *)Shared(&index,4u,"dilated conv slot");
	uint32_t *rb = (uint32_t *)Shared(&begin,8u,"dilated conv begin");
	uint16_t *in = (uint16_t *)Shared(&input,(uint64_t)ROWS * CHANNELS * 2u,"dilated conv input");
	uint16_t *w = (uint16_t *)Shared(&weight,CHANNELS * TAPS * 2u,"dilated conv weight");
	uint16_t *out = (uint16_t *)Shared(&output,(uint64_t)ROWS * CHANNELS * 2u,"dilated conv output");
	SparkOpsSequences sequences;
	SparkConvParams params;
	Check clean, corrupted;
	uint32_t pass, row, c, tap;
	FillBf16(in,(uint64_t)ROWS * CHANNELS,1.0);
	FillBf16(w,CHANNELS * TAPS,0.5);
	memset(&params,0,sizeof(params));
	params.channels = CHANNELS;
	params.row_stride = CHANNELS;
	params.sequences = 1u;
	params.kernel_taps = TAPS;
	params.dilation = DILATION;
	params.commit = 1u;
	memset(&sequences,0,sizeof(sequences));
	sequences.state_index = Whole(&index);
	sequences.row_begin = Whole(&begin);
	sequences.sequences = 1u;
	sequences.commit = 1u;
	slot[0] = 0u;
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted;
		const uint16_t saved = w[77u * TAPS];
		memset(check,0,sizeof(*check));
		memset(win,0,(size_t)CHANNELS * SPAN * 2u);
		if ( pass == 1u )
			w[77u * TAPS] = ToBf16(Bf16(saved) + 2.0f);
		rb[0] = 0u;
		rb[1] = FIRST;
		if ( !Run(SparkOpsCausalConv(&ops,queue,Whole(&window),&sequences,Whole(&input),Whole(&weight),Whole(&output),&params),"causal_conv dilated first") )
			break;
		rb[0] = FIRST;
		rb[1] = ROWS;
		if ( !Run(SparkOpsCausalConv(&ops,queue,Whole(&window),&sequences,Whole(&input),Whole(&weight),Whole(&output),&params),"causal_conv dilated second") )
			break;
		w[77u * TAPS] = saved;
		for ( row = 0u; row < ROWS; row++ )
			for ( c = 0u; c < CHANNELS; c++ )
			{
				float total = 0.0f;
				for ( tap = 0u; tap < TAPS; tap++ )
				{
					const int32_t source = (int32_t)row - (int32_t)((TAPS - 1u - tap) * DILATION);
					total += (source >= 0 ? Bf16(in[(uint64_t)source * CHANNELS + c]) : 0.0f) * Bf16(w[c * TAPS + tap]);
				}
				const double rounded = RoundBf16(total), y = rounded * Sigmoid(rounded);
				Observe(check,Bf16(out[(uint64_t)row * CHANNELS + c]),y,UNIT_BF16 * fabs(y) + 2.0 * FUNCTION_ERROR * fabs(y));
			}
	}
	Report("causal_conv_dilated","10240 channels, 4 taps dilation 3, 7 rows then 4",&clean,&corrupted,
		"u|y| + 2*16 eps32 |y|: taps x[t-9], x[t-6], x[t-3], x[t] summed in fp32 oldest first, rounded to bf16, then swish; the window carries over");
	SparkDeviceFree(&window);
	SparkDeviceFree(&index);
	SparkDeviceFree(&begin);
	SparkDeviceFree(&input);
	SparkDeviceFree(&weight);
	SparkDeviceFree(&output);
}

typedef struct DeltaReference
{
	double *state;
	double *bound;
} DeltaReference;

static void DeltaStep(DeltaReference *ref, const uint16_t *mix, const uint16_t *gates, const float *a_log, const float *dt_bias, uint32_t row,
	double *out, double *tolerance)
{
	enum { KH = 16, VH = 48, D = 128, MIX = 16384 };
	const uint16_t *m = mix + (uint64_t)row * MIX, *g = gates + (uint64_t)row * 96u;
	uint32_t head, i, v;
	for ( head = 0u; head < VH; head++ )
	{
		const uint32_t kh = head / 3u;
		double q[D], k[D], qs = 0.0, ks = 0.0;
		for ( i = 0u; i < D; i++ )
		{
			q[i] = Bf16(m[kh * D + i]);
			k[i] = Bf16(m[2048u + kh * D + i]);
			qs += q[i] * q[i];
			ks += k[i] * k[i];
		}
		for ( i = 0u; i < D; i++ )
		{
			q[i] *= 1.0 / sqrt(qs + 1e-6) / sqrt((double)D);
			k[i] *= 1.0 / sqrt(ks + 1e-6);
		}
		const double shifted = Bf16(g[48u + head]) + dt_bias[head];
		const double softplus = shifted > 20.0 ? shifted : log1p(exp(shifted));
		const double decay = exp(-exp((double)a_log[head]) * softplus), beta = Sigmoid(Bf16(g[head]));
		for ( v = 0u; v < D; v++ )
		{
			double *s = ref->state + ((uint64_t)head * D) * D + v;
			double predicted = 0.0, result = 0.0, magnitude = 0.0, qnorm = 0.0;
			const double value = Bf16(m[4096u + head * D + v]);
			for ( i = 0u; i < D; i++ )
			{
				s[(uint64_t)i * D] *= decay;
				predicted += s[(uint64_t)i * D] * k[i];
			}
			for ( i = 0u; i < D; i++ )
				s[(uint64_t)i * D] += beta * (value - predicted) * k[i];
			for ( i = 0u; i < D; i++ )
			{
				result += s[(uint64_t)i * D] * q[i];
				magnitude += fabs(s[(uint64_t)i * D] * q[i]);
				qnorm += fabs(q[i]);
			}
			double *b = ref->bound + (uint64_t)head * D + v, smax = 0.0;
			for ( i = 0u; i < D; i++ )
				if ( fabs(s[(uint64_t)i * D]) > smax )
					smax = fabs(s[(uint64_t)i * D]);
			*b = decay * *b + (4.0 * Gamma(D) + 16.0 * FUNCTION_ERROR) * (smax + fabs(value));
			out[head * D + v] = result;
			tolerance[head * D + v] = UNIT_BF16 * fabs(result) + (1.0 + UNIT_BF16) * (Gamma(D) * magnitude + *b * qnorm + 4.0 * FUNCTION_ERROR * magnitude);
		}
	}
}


enum { TREE_ROWS = 7, TREE_PATHS = 3, TREE_PATH_ROWS = 4 };
static const uint32_t tree_parents[TREE_ROWS] = { 0xffffffffu, 0u, 1u, 2u, 1u, 4u, 0u };
static const uint32_t tree_depths[TREE_ROWS] = { 0u, 1u, 2u, 3u, 2u, 3u, 1u };
static const uint32_t tree_paths[TREE_PATHS][TREE_PATH_ROWS] = { { 0u, 1u, 2u, 3u }, { 0u, 1u, 4u, 5u }, { 0u, 6u, 0u, 0u } };
static const uint32_t tree_lengths[TREE_PATHS] = { 4u, 4u, 2u };
static const uint32_t tree_loads[TREE_ROWS] = { 0u, 0u, 0u, 0u, 1u, 0u, 2u };
static const uint32_t tree_saves[TREE_ROWS] = { 2u, 1u, 0u, 0u, 0u, 0u, 0u };

static void ObserveTreeRows(Check *check, const uint16_t *tree, const uint16_t *chain, uint32_t stride, uint32_t width, uint32_t path, uint32_t control)
{
	uint32_t k, c;
	for ( k = 0u; k < tree_lengths[path]; k++ )
	{
		const uint32_t row = tree_paths[path][k];
		if ( control != 0u && tree_depths[row] == k && row == k )
			continue;
		for ( c = 0u; c < width; c++ )
			Observe(check,Bf16(tree[(uint64_t)row * stride + c]),Bf16(chain[(uint64_t)k * stride + c]),0.0);
	}
}

static void TestCausalConvTree(void)
{
	enum { CHANNELS = 1024, STRIDE = 1536, COMMITTED = 20, TAPS = 4 };
	SparkDeviceBuffer window, index, begin, input, weight, output, parent, chain_input, chain_output;
	uint16_t *in = (uint16_t *)Shared(&input,(uint64_t)(COMMITTED + TREE_ROWS) * STRIDE * 2u,"conv tree input");
	uint16_t *w = (uint16_t *)Shared(&weight,CHANNELS * TAPS * 2u,"conv tree weight");
	uint16_t *out = (uint16_t *)Shared(&output,(uint64_t)TREE_ROWS * STRIDE * 2u,"conv tree output");
	uint16_t *cin = (uint16_t *)Shared(&chain_input,(uint64_t)TREE_PATH_ROWS * STRIDE * 2u,"conv chain input");
	uint16_t *cout = (uint16_t *)Shared(&chain_output,(uint64_t)TREE_PATH_ROWS * STRIDE * 2u,"conv chain output");
	uint16_t *trunk = (uint16_t *)malloc((size_t)TREE_PATH_ROWS * STRIDE * 2u);
	uint32_t *slot = (uint32_t *)Shared(&index,4u,"conv tree slot");
	uint32_t *rb = (uint32_t *)Shared(&begin,8u,"conv tree begin");
	uint32_t *par = (uint32_t *)Shared(&parent,TREE_ROWS * 4u,"conv tree parents");
	SparkOpsSequences sequences;
	SparkConvParams params;
	Check clean, corrupted;
	uint32_t pass, path, k;
	(void)Shared(&window,(uint64_t)2u * CHANNELS * TAPS * 2u,"conv tree window");
	FillBf16(in,(uint64_t)(COMMITTED + TREE_ROWS) * STRIDE,1.0);
	FillBf16(w,CHANNELS * TAPS,0.5);
	memcpy(par,tree_parents,sizeof(tree_parents));
	memset(&params,0,sizeof(params));
	params.channels = CHANNELS;
	params.row_stride = STRIDE;
	params.sequences = 1u;
	params.kernel_taps = TAPS;
	memset(&sequences,0,sizeof(sequences));
	sequences.state_index = Whole(&index);
	sequences.row_begin = Whole(&begin);
	sequences.sequences = 1u;
	sequences.parent_rows = Whole(&parent);
	slot[0] = 1u;
	memset(window.host,0,(size_t)2u * CHANNELS * TAPS * 2u);
	params.commit = sequences.commit = 1u;
	rb[0] = 0u;
	rb[1] = COMMITTED;
	if ( !Run(SparkOpsCausalConv(&ops,queue,Whole(&window),&sequences,Whole(&input),Whole(&weight),Whole(&input),&params),"causal_conv tree prefix") )
		return;
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted;
		memset(check,0,sizeof(*check));
		params.commit = sequences.commit = 0u;
		params.tree = sequences.tree = 1u;
		rb[0] = 0u;
		rb[1] = TREE_ROWS;
		if ( !Run(SparkOpsCausalConv(&ops,queue,Whole(&window),&sequences,SparkTensorSlice(Whole(&input),(uint64_t)COMMITTED * STRIDE * 2u,(uint64_t)TREE_ROWS * STRIDE * 2u),
			Whole(&weight),Whole(&output),&params),"causal_conv tree") )
			return;
		params.tree = sequences.tree = 0u;
		for ( path = 0u; path < TREE_PATHS; path++ )
		{
			for ( k = 0u; k < tree_lengths[path]; k++ )
				memcpy(cin + (uint64_t)k * STRIDE,in + (uint64_t)(COMMITTED + tree_paths[path][k]) * STRIDE,(size_t)STRIDE * 2u);
			rb[1] = tree_lengths[path];
			if ( !Run(SparkOpsCausalConv(&ops,queue,Whole(&window),&sequences,Whole(&chain_input),Whole(&weight),Whole(&chain_output),&params),"causal_conv tree path") )
				return;
			if ( path == 0u )
				memcpy(trunk,cout,(size_t)TREE_PATH_ROWS * STRIDE * 2u);
			ObserveTreeRows(check,out,pass == 0u ? cout : trunk,STRIDE,CHANNELS,path,pass);
		}
	}
	Report("causal_conv_silu tree","1024 channels, 20 committed rows, a 7-row tree with two branches",&clean,&corrupted,
		"a tree row equals the same row of its root path run as a chain, bit for bit; the control compares branch rows with trunk rows of equal depth");
	free(trunk);
	SparkDeviceFree(&window);
	SparkDeviceFree(&index);
	SparkDeviceFree(&begin);
	SparkDeviceFree(&input);
	SparkDeviceFree(&weight);
	SparkDeviceFree(&output);
	SparkDeviceFree(&parent);
	SparkDeviceFree(&chain_input);
	SparkDeviceFree(&chain_output);
}

static void TestGatedDeltaTree(void)
{
	enum { KH = 4, VH = 8, D = 128, MIX = 3072, GATES = 2 * VH, COMMITTED = 12, WIDTH = VH * D };
	SparkDeviceBuffer state, index, begin, mix, gates, alog, bias, scratch, out, loads, saves, snapshots, chain_mix, chain_gates, chain_out;
	float *s = (float *)Shared(&state,(uint64_t)2u * VH * D * D * 4u,"delta tree state");
	uint32_t *slot = (uint32_t *)Shared(&index,4u,"delta tree slot");
	uint32_t *rb = (uint32_t *)Shared(&begin,8u,"delta tree begin");
	uint16_t *m = (uint16_t *)Shared(&mix,(uint64_t)(COMMITTED + TREE_ROWS) * MIX * 2u,"delta tree mix");
	uint16_t *g = (uint16_t *)Shared(&gates,(uint64_t)(COMMITTED + TREE_ROWS) * GATES * 2u,"delta tree gates");
	float *al = (float *)Shared(&alog,VH * 4u,"delta tree a_log");
	float *db = (float *)Shared(&bias,VH * 4u,"delta tree dt_bias");
	uint16_t *o = (uint16_t *)Shared(&out,(uint64_t)(COMMITTED + TREE_ROWS) * WIDTH * 2u,"delta tree out");
	uint32_t *ld = (uint32_t *)Shared(&loads,TREE_ROWS * 4u,"delta tree loads");
	uint32_t *sv = (uint32_t *)Shared(&saves,TREE_ROWS * 4u,"delta tree saves");
	uint16_t *cm = (uint16_t *)Shared(&chain_mix,(uint64_t)TREE_PATH_ROWS * MIX * 2u,"delta chain mix");
	uint16_t *cg = (uint16_t *)Shared(&chain_gates,(uint64_t)TREE_PATH_ROWS * GATES * 2u,"delta chain gates");
	uint16_t *co = (uint16_t *)Shared(&chain_out,(uint64_t)TREE_PATH_ROWS * WIDTH * 2u,"delta chain out");
	uint16_t *trunk = (uint16_t *)malloc((size_t)TREE_PATH_ROWS * WIDTH * 2u);
	SparkOpsSequences sequences;
	SparkDeltaParams params;
	Check clean, corrupted;
	uint32_t pass, path, k, i;
	(void)Shared(&scratch,SparkOpsDeltaScratchBytes(COMMITTED + TREE_ROWS,KH,VH,D),"delta tree scratch");
	(void)Shared(&snapshots,(uint64_t)SPARK_DELTA_SNAPSHOT_MAX * VH * D * D * 4u,"delta tree snapshots");
	FillBf16(m,(uint64_t)(COMMITTED + TREE_ROWS) * MIX,1.0);
	FillBf16(g,(uint64_t)(COMMITTED + TREE_ROWS) * GATES,2.0);
	for ( i = 0u; i < VH; i++ )
	{
		al[i] = (float)(Normal() * 0.5);
		db[i] = (float)(Normal() * 0.5);
	}
	memcpy(ld,tree_loads,sizeof(tree_loads));
	memcpy(sv,tree_saves,sizeof(tree_saves));
	memset(&params,0,sizeof(params));
	params.sequences = 1u;
	params.key_heads = KH;
	params.value_heads = VH;
	params.key_dimension = D;
	params.value_dimension = D;
	params.mix_stride = MIX;
	params.query_offset = 0u;
	params.key_offset = KH * D;
	params.value_offset = 2u * KH * D;
	params.gate_stride = GATES;
	params.beta_offset = 0u;
	params.decay_offset = VH;
	params.output_stride = WIDTH;
	params.epsilon = 1e-6f;
	memset(&sequences,0,sizeof(sequences));
	sequences.state_index = Whole(&index);
	sequences.row_begin = Whole(&begin);
	sequences.sequences = 1u;
	sequences.state_loads = Whole(&loads);
	sequences.state_saves = Whole(&saves);
	sequences.snapshots = Whole(&snapshots);
	slot[0] = 1u;
	memset(s,0,(size_t)2u * VH * D * D * 4u);
	params.commit = sequences.commit = 1u;
	params.rows = COMMITTED;
	rb[0] = 0u;
	rb[1] = COMMITTED;
	if ( !Run(SparkOpsGatedDelta(&ops,queue,Whole(&state),&sequences,Whole(&mix),Whole(&gates),Whole(&alog),Whole(&bias),Whole(&scratch),Whole(&out),&params),
		"gated_delta tree prefix") )
		return;
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted;
		memset(check,0,sizeof(*check));
		params.commit = sequences.commit = 0u;
		params.tree = sequences.tree = 1u;
		params.rows = TREE_ROWS;
		rb[1] = TREE_ROWS;
		if ( !Run(SparkOpsGatedDelta(&ops,queue,Whole(&state),&sequences,SparkTensorSlice(Whole(&mix),(uint64_t)COMMITTED * MIX * 2u,(uint64_t)TREE_ROWS * MIX * 2u),
			SparkTensorSlice(Whole(&gates),(uint64_t)COMMITTED * GATES * 2u,(uint64_t)TREE_ROWS * GATES * 2u),Whole(&alog),Whole(&bias),Whole(&scratch),Whole(&out),&params),
			"gated_delta tree") )
			return;
		params.tree = sequences.tree = 0u;
		for ( path = 0u; path < TREE_PATHS; path++ )
		{
			for ( k = 0u; k < tree_lengths[path]; k++ )
			{
				memcpy(cm + (uint64_t)k * MIX,m + (uint64_t)(COMMITTED + tree_paths[path][k]) * MIX,(size_t)MIX * 2u);
				memcpy(cg + (uint64_t)k * GATES,g + (uint64_t)(COMMITTED + tree_paths[path][k]) * GATES,(size_t)GATES * 2u);
			}
			params.rows = tree_lengths[path];
			rb[1] = tree_lengths[path];
			if ( !Run(SparkOpsGatedDelta(&ops,queue,Whole(&state),&sequences,Whole(&chain_mix),Whole(&chain_gates),Whole(&alog),Whole(&bias),Whole(&scratch),Whole(&chain_out),
				&params),"gated_delta tree path") )
				return;
			if ( path == 0u )
				memcpy(trunk,co,(size_t)TREE_PATH_ROWS * WIDTH * 2u);
			ObserveTreeRows(check,o,pass == 0u ? co : trunk,WIDTH,WIDTH,path,pass);
		}
	}
	Report("gated_delta_rule tree","4 key / 8 value heads x 128, 12 committed rows, a 7-row tree with two branches",&clean,&corrupted,
		"a tree row equals the same row of its root path run as a chain, bit for bit, through the branch snapshots; the control compares branch rows with trunk rows of equal depth");
	free(trunk);
	SparkDeviceFree(&state);
	SparkDeviceFree(&index);
	SparkDeviceFree(&begin);
	SparkDeviceFree(&mix);
	SparkDeviceFree(&gates);
	SparkDeviceFree(&alog);
	SparkDeviceFree(&bias);
	SparkDeviceFree(&scratch);
	SparkDeviceFree(&out);
	SparkDeviceFree(&loads);
	SparkDeviceFree(&saves);
	SparkDeviceFree(&snapshots);
	SparkDeviceFree(&chain_mix);
	SparkDeviceFree(&chain_gates);
	SparkDeviceFree(&chain_out);
}

static void TestGatedDelta(void)
{
	enum { KH = 16, VH = 48, D = 128, MIX = 16384, FIRST = 200, SECOND = 3, ROWS = FIRST + SECOND };
	SparkDeviceBuffer state, index, begin, mix, gates, alog, bias, scratch, out;
	float *s = (float *)Shared(&state,(uint64_t)2u * VH * D * D * 4u,"delta state");
	uint32_t *slot = (uint32_t *)Shared(&index,4u,"delta slot");
	uint32_t *rb = (uint32_t *)Shared(&begin,8u,"delta begin");
	uint16_t *m = (uint16_t *)Shared(&mix,(uint64_t)ROWS * MIX * 2u,"delta mix");
	uint16_t *g = (uint16_t *)Shared(&gates,(uint64_t)ROWS * 96u * 2u,"delta gates");
	float *al = (float *)Shared(&alog,VH * 4u,"delta a_log");
	float *db = (float *)Shared(&bias,VH * 4u,"delta dt_bias");
	uint16_t *o = (uint16_t *)Shared(&out,(uint64_t)ROWS * VH * D * 2u,"delta out");
	DeltaReference ref;
	double *ref_out = (double *)malloc(VH * D * sizeof(double)), *ref_tol = (double *)malloc(VH * D * sizeof(double));
	SparkOpsSequences sequences;
	SparkDeltaParams params;
	Check clean, corrupted;
	uint32_t pass, row, i;
	(void)Shared(&scratch,SparkOpsDeltaScratchBytes(ROWS,KH,VH,D),"delta scratch");
	FillBf16(m,(uint64_t)ROWS * MIX,1.0);
	FillBf16(g,(uint64_t)ROWS * 96u,2.0);
	for ( i = 0u; i < VH; i++ )
	{
		al[i] = (float)(Normal() * 0.5);
		db[i] = (float)(Normal() * 0.5);
	}
	ref.state = (double *)malloc((size_t)VH * D * D * sizeof(double));
	ref.bound = (double *)malloc((size_t)VH * D * sizeof(double));
	memset(&params,0,sizeof(params));
	params.sequences = 1u;
	params.key_heads = KH;
	params.value_heads = VH;
	params.key_dimension = D;
	params.value_dimension = D;
	params.mix_stride = MIX;
	params.query_offset = 0u;
	params.key_offset = 2048u;
	params.value_offset = 4096u;
	params.gate_stride = 96u;
	params.beta_offset = 0u;
	params.decay_offset = 48u;
	params.output_stride = VH * D;
	params.commit = 1u;
	params.epsilon = 1e-6f;
	memset(&sequences,0,sizeof(sequences));
	sequences.state_index = Whole(&index);
	sequences.row_begin = Whole(&begin);
	sequences.sequences = 1u;
	sequences.commit = 1u;
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted;
		const uint64_t poke = (uint64_t)(FIRST - 1u) * MIX + 4096u + 5u * D + 9u;
		const uint16_t saved = m[poke];
		memset(check,0,sizeof(*check));
		memset(s,0,(size_t)2u * VH * D * D * 4u);
		memset(ref.state,0,(size_t)VH * D * D * sizeof(double));
		memset(ref.bound,0,(size_t)VH * D * sizeof(double));
		slot[0] = 1u;
		if ( pass == 1u )
			m[poke] = ToBf16(Bf16(saved) + 2.0f);
		params.rows = FIRST;
		rb[0] = 0u;
		rb[1] = FIRST;
		if ( !Run(SparkOpsGatedDelta(&ops,queue,Whole(&state),&sequences,Whole(&mix),Whole(&gates),Whole(&alog),Whole(&bias),Whole(&scratch),Whole(&out),
			&params),"gated_delta first") )
			break;
		params.rows = SECOND;
		rb[0] = 0u;
		rb[1] = SECOND;
		if ( !Run(SparkOpsGatedDelta(&ops,queue,Whole(&state),&sequences,SparkTensorSlice(Whole(&mix),(uint64_t)FIRST * MIX * 2u,(uint64_t)SECOND * MIX * 2u),
			SparkTensorSlice(Whole(&gates),(uint64_t)FIRST * 96u * 2u,(uint64_t)SECOND * 96u * 2u),Whole(&alog),Whole(&bias),Whole(&scratch),
			SparkTensorSlice(Whole(&out),(uint64_t)FIRST * VH * D * 2u,(uint64_t)SECOND * VH * D * 2u),&params),"gated_delta second") )
			break;
		m[poke] = saved;
		for ( row = 0u; row < ROWS; row++ )
		{
			DeltaStep(&ref,m,g,al,db,row,ref_out,ref_tol);
			for ( i = 0u; i < VH * D; i++ )
				Observe(check,Bf16(o[(uint64_t)row * VH * D + i]),ref_out[i],ref_tol[i]);
		}
	}
	Report("gated_delta_rule","16 key / 48 value heads x 128, 200 rows then 3",&clean,&corrupted,
		"u|o| + (1+u)(gamma_128 sum|S q| + B_t sum|q| + 4*16 eps32 sum|S q|), B_t = decay*B_{t-1} + (4 gamma_128 + 16*16 eps32)(max|S| + |v|)");
	free(ref.state);
	free(ref.bound);
	free(ref_out);
	free(ref_tol);
	SparkDeviceFree(&state);
	SparkDeviceFree(&index);
	SparkDeviceFree(&begin);
	SparkDeviceFree(&mix);
	SparkDeviceFree(&gates);
	SparkDeviceFree(&alog);
	SparkDeviceFree(&bias);
	SparkDeviceFree(&scratch);
	SparkDeviceFree(&out);
}

static void RouteGroupsReference(const float *logits, const float *bias, uint32_t grouped, uint32_t *chosen, double *weight)
{
	enum { EXPERTS = 512u, GROUPS = 8u, OPEN = 4u, TOP = 8u, PER = EXPERTS / GROUPS };
	float score[EXPERTS], selection[EXPERTS], group_score[GROUPS], total = 0.0f;
	uint32_t open[GROUPS], expert, group, pick;
	for ( expert = 0u; expert < EXPERTS; expert++ )
	{
		score[expert] = (float)Sigmoid(logits[expert]);
		selection[expert] = score[expert] + bias[expert];
	}
	for ( group = 0u; group < GROUPS; group++ )
	{
		float first = -INFINITY, second = -INFINITY;
		for ( expert = group * PER; expert < (group + 1u) * PER; expert++ )
			if ( selection[expert] > first )
			{
				second = first;
				first = selection[expert];
			}
			else if ( selection[expert] > second )
				second = selection[expert];
		group_score[group] = first + second;
		open[group] = grouped != 0u ? 0u : 1u;
	}
	for ( pick = 0u; grouped != 0u && pick < OPEN; pick++ )
	{
		uint32_t best = GROUPS;
		for ( group = 0u; group < GROUPS; group++ )
			if ( open[group] == 0u && (best == GROUPS || group_score[group] > group_score[best]) )
				best = group;
		open[best] = 1u;
	}
	for ( pick = 0u; pick < TOP; pick++ )
	{
		uint32_t best = EXPERTS;
		for ( expert = 0u; expert < EXPERTS; expert++ )
			if ( open[expert / PER] != 0u && (best == EXPERTS || selection[expert] > selection[best]) )
				best = expert;
		chosen[pick] = best;
		selection[best] = -INFINITY;
		total += score[best];
	}
	for ( pick = 0u; pick < TOP; pick++ )
		weight[pick] = score[chosen[pick]] / (total + 1e-20f) * 2.5;
}

static void TestRouteGroups(uint32_t rows)
{
	enum { EXPERTS = 512u, TOP = 8u };
	SparkDeviceBuffer logits, bias, experts, weights;
	float *lv = (float *)Shared(&logits,(uint64_t)rows * EXPERTS * 4u,"group route logits");
	float *bv = (float *)Shared(&bias,EXPERTS * 4u,"group route bias");
	uint32_t *ev = (uint32_t *)Shared(&experts,(uint64_t)rows * TOP * 4u,"group route experts");
	float *wv = (float *)Shared(&weights,(uint64_t)rows * TOP * 4u,"group route weights");
	SparkRouteParams route;
	Check clean, corrupted;
	char shape[64];
	uint32_t pass, row, pick, chosen[TOP];
	double weight[TOP];
	for ( row = 0u; row < rows * EXPERTS; row++ )
		lv[row] = (float)(Normal() * 2.0);
	for ( row = 0u; row < EXPERTS; row++ )
		bv[row] = (float)(Normal() * 0.05);
	memset(&route,0,sizeof(route));
	route.rows = rows;
	route.experts = EXPERTS;
	route.top_k = TOP;
	route.width = 1u;
	route.logit_stride = EXPERTS;
	route.scale = 2.5f;
	route.groups = 8u;
	route.topk_groups = 4u;
	if ( Run(SparkOpsRouteSigmoid(&ops,queue,Whole(&logits),Whole(&bias),Whole(&experts),Whole(&weights),&route),"route_sigmoid groups") )
		for ( pass = 0u; pass < 2u; pass++ )
		{
			Check *check = pass == 0u ? &clean : &corrupted;
			memset(check,0,sizeof(*check));
			for ( row = 0u; row < rows; row++ )
			{
				RouteGroupsReference(lv + (uint64_t)row * EXPERTS,bv,pass == 0u ? 1u : 0u,chosen,weight);
				for ( pick = 0u; pick < TOP; pick++ )
				{
					Observe(check,(double)ev[row * TOP + pick],(double)chosen[pick],0.0);
					Observe(check,wv[row * TOP + pick],weight[pick],8.0 * FUNCTION_ERROR * weight[pick]);
				}
			}
		}
	snprintf(shape,sizeof(shape),"rows %u, 512 experts in 8 groups, 4 open, top 8",rows);
	Report("route_sigmoid_groups",shape,&clean,&corrupted,"experts exact, weights to 8*16 eps32 relative; the control routes without the groups");
	SparkDeviceFree(&logits);
	SparkDeviceFree(&bias);
	SparkDeviceFree(&experts);
	SparkDeviceFree(&weights);
}

static void TestRoutePinned(uint32_t rows)
{
	enum { EXPERTS = 256u, TOP = 8u };
	SparkDeviceBuffer logits, bias, pinned, experts, weights;
	float *lv = (float *)Shared(&logits,(uint64_t)rows * EXPERTS * 4u,"pinned route logits");
	float *bv = (float *)Shared(&bias,EXPERTS * 4u,"pinned route bias");
	uint32_t *pv = (uint32_t *)Shared(&pinned,(uint64_t)rows * TOP * 4u,"pinned route experts in");
	uint32_t *ev = (uint32_t *)Shared(&experts,(uint64_t)rows * TOP * 4u,"pinned route experts out");
	float *wv = (float *)Shared(&weights,(uint64_t)rows * TOP * 4u,"pinned route weights");
	SparkRouteParams route;
	Check clean, corrupted;
	char shape[64];
	uint32_t pass, row, pick, expert;
	for ( row = 0u; row < rows * EXPERTS; row++ )
		lv[row] = (float)(Normal() * 2.0);
	for ( row = 0u; row < EXPERTS; row++ )
		bv[row] = (float)(Normal() * 0.05);
	for ( row = 0u; row < rows; row++ )
		for ( pick = 0u; pick < TOP; pick++ )
			pv[row * TOP + pick] = (row * 37u + pick * 29u + 3u) % EXPERTS;
	memset(&route,0,sizeof(route));
	route.rows = rows;
	route.experts = EXPERTS;
	route.top_k = TOP;
	route.width = 1u;
	route.logit_stride = EXPERTS;
	route.scale = 2.5f;
	if ( Run(SparkOpsRouteSigmoidPinned(&ops,queue,Whole(&logits),Whole(&bias),Whole(&pinned),Whole(&experts),Whole(&weights),&route),"route_sigmoid pinned") )
		for ( pass = 0u; pass < 2u; pass++ )
		{
			Check *check = pass == 0u ? &clean : &corrupted;
			memset(check,0,sizeof(*check));
			for ( row = 0u; row < rows; row++ )
			{
				double score[EXPERTS], selection[EXPERTS], total = 0.0;
				uint32_t chosen[TOP];
				for ( expert = 0u; expert < EXPERTS; expert++ )
				{
					score[expert] = Sigmoid(lv[(uint64_t)row * EXPERTS + expert]);
					selection[expert] = score[expert] + bv[expert];
				}
				for ( pick = 0u; pick < TOP; pick++ )
				{
					uint32_t best = EXPERTS;
					if ( pass == 0u )
						best = pv[row * TOP + pick];
					else
					{
						for ( expert = 0u; expert < EXPERTS; expert++ )
							if ( best == EXPERTS || selection[expert] > selection[best] )
								best = expert;
						selection[best] = -INFINITY;
					}
					chosen[pick] = best;
					total += score[best];
				}
				for ( pick = 0u; pick < TOP; pick++ )
				{
					const double weight = score[chosen[pick]] / (total + 1e-20) * 2.5;
					Observe(check,(double)ev[row * TOP + pick],(double)chosen[pick],0.0);
					Observe(check,wv[row * TOP + pick],weight,8.0 * FUNCTION_ERROR * weight);
				}
			}
		}
	snprintf(shape,sizeof(shape),"rows %u, 256 experts, top 8 pinned",rows);
	Report("route_sigmoid_pinned",shape,&clean,&corrupted,"the pinned experts exactly, weights from their unbiased scores to 8*16 eps32 relative; the control is the router's own choice");
	SparkDeviceFree(&logits);
	SparkDeviceFree(&bias);
	SparkDeviceFree(&pinned);
	SparkDeviceFree(&experts);
	SparkDeviceFree(&weights);
}

static void TestRouteWide(uint32_t rows)
{
	enum { EXPERTS = 896u, TOP = 16u };
	SparkDeviceBuffer logits, bias, experts, weights;
	float *lv = (float *)Shared(&logits,(uint64_t)rows * EXPERTS * 4u,"wide route logits");
	float *bv = (float *)Shared(&bias,EXPERTS * 4u,"wide route bias");
	uint32_t *ev = (uint32_t *)Shared(&experts,(uint64_t)rows * TOP * 4u,"wide route experts");
	float *wv = (float *)Shared(&weights,(uint64_t)rows * TOP * 4u,"wide route weights");
	SparkRouteParams route;
	Check clean, corrupted;
	char shape[64];
	uint32_t pass, row, pick, expert;
	for ( row = 0u; row < rows * EXPERTS; row++ )
		lv[row] = (float)(Normal() * 2.0);
	for ( row = 0u; row < EXPERTS; row++ )
		bv[row] = (float)(Normal() * 0.3);
	memset(&route,0,sizeof(route));
	route.rows = rows;
	route.experts = EXPERTS;
	route.top_k = TOP;
	route.width = 1u;
	route.logit_stride = EXPERTS;
	route.scale = 1.0f;
	route.tree_sum = 1u;
	if ( Run(SparkOpsRouteSigmoid(&ops,queue,Whole(&logits),Whole(&bias),Whole(&experts),Whole(&weights),&route),"route_sigmoid wide") )
		for ( pass = 0u; pass < 2u; pass++ )
		{
			Check *check = pass == 0u ? &clean : &corrupted;
			memset(check,0,sizeof(*check));
			for ( row = 0u; row < rows; row++ )
			{
				double score[EXPERTS], selection[EXPERTS], total = 0.0;
				uint32_t chosen[TOP];
				for ( expert = 0u; expert < EXPERTS; expert++ )
				{
					score[expert] = Sigmoid(lv[(uint64_t)row * EXPERTS + expert]);
					selection[expert] = (double)(float)score[expert] + (pass == 0u ? bv[expert] : 0.0);
				}
				for ( pick = 0u; pick < TOP; pick++ )
				{
					uint32_t best = 0u;
					for ( expert = 1u; expert < EXPERTS; expert++ )
						if ( selection[expert] > selection[best] )
							best = expert;
					chosen[pick] = best;
					selection[best] = -INFINITY;
					total += score[best];
				}
				for ( pick = 0u; pick < TOP; pick++ )
				{
					const double weight = score[chosen[pick]] / total;
					Observe(check,(double)ev[row * TOP + pick],(double)chosen[pick],0.0);
					Observe(check,wv[row * TOP + pick],weight,8.0 * FUNCTION_ERROR * weight);
				}
			}
		}
	snprintf(shape,sizeof(shape),"rows %u, 896 experts, top 16, tree sum",rows);
	Report("route_sigmoid_wide",shape,&clean,&corrupted,"experts exact, weights to 8*16 eps32 relative; the control routes without the bias");
	SparkDeviceFree(&logits);
	SparkDeviceFree(&bias);
	SparkDeviceFree(&experts);
	SparkDeviceFree(&weights);
}

static void ChannelDeltaStep(DeltaReference *ref, const uint16_t *mix, const uint16_t *decay_logits, const uint16_t *beta_logits, const float *a_log,
	const float *dt_bias, uint32_t row, double *out, double *tolerance)
{
	enum { H = 4, D = 128, W = H * D, MIX = 3 * W };
	const uint16_t *m = mix + (uint64_t)row * MIX;
	uint32_t head, i, v;
	for ( head = 0u; head < H; head++ )
	{
		double q[D], k[D], decay[D], qs = 0.0, ks = 0.0, largest = 0.0;
		for ( i = 0u; i < D; i++ )
		{
			q[i] = Bf16(m[head * D + i]);
			k[i] = Bf16(m[W + head * D + i]);
			qs += q[i] * q[i];
			ks += k[i] * k[i];
			decay[i] = exp(-5.0 * Sigmoid(exp((double)a_log[head]) * ((double)Bf16(decay_logits[(uint64_t)row * W + head * D + i]) + dt_bias[head * D + i])));
			if ( decay[i] > largest )
				largest = decay[i];
		}
		for ( i = 0u; i < D; i++ )
		{
			q[i] *= 1.0 / sqrt(qs + 1e-6) / sqrt((double)D);
			k[i] *= 1.0 / sqrt(ks + 1e-6);
		}
		const double beta = Sigmoid(Bf16(beta_logits[(uint64_t)row * H + head]));
		for ( v = 0u; v < D; v++ )
		{
			double *s = ref->state + ((uint64_t)head * D) * D + v;
			double predicted = 0.0, result = 0.0, magnitude = 0.0, qnorm = 0.0, smax = 0.0;
			const double value = Bf16(m[2u * W + head * D + v]);
			for ( i = 0u; i < D; i++ )
			{
				s[(uint64_t)i * D] *= decay[i];
				predicted += s[(uint64_t)i * D] * k[i];
			}
			for ( i = 0u; i < D; i++ )
				s[(uint64_t)i * D] += beta * (value - predicted) * k[i];
			for ( i = 0u; i < D; i++ )
			{
				result += s[(uint64_t)i * D] * q[i];
				magnitude += fabs(s[(uint64_t)i * D] * q[i]);
				qnorm += fabs(q[i]);
				if ( fabs(s[(uint64_t)i * D]) > smax )
					smax = fabs(s[(uint64_t)i * D]);
			}
			double *b = ref->bound + (uint64_t)head * D + v;
			*b = largest * *b + (4.0 * Gamma(D) + 64.0 * FUNCTION_ERROR) * (smax + fabs(value));
			out[head * D + v] = result;
			tolerance[head * D + v] = UNIT_BF16 * fabs(result) + (1.0 + UNIT_BF16) * (Gamma(D) * magnitude + *b * qnorm + 4.0 * FUNCTION_ERROR * magnitude);
		}
	}
}

static void TestDeltaPrenorm(void)
{
	enum { H = 4, D = 128, W = H * D, MIX = 3 * W, ROWS = 3 };
	SparkDeviceBuffer state, index, begin, mix, decays, betas, alog, bias, scratch, out;
	float *s = (float *)Shared(&state,(uint64_t)2u * H * D * D * 4u,"prenorm delta state");
	uint32_t *slot = (uint32_t *)Shared(&index,4u,"prenorm delta slot");
	uint32_t *rb = (uint32_t *)Shared(&begin,8u,"prenorm delta begin");
	uint16_t *m = (uint16_t *)Shared(&mix,(uint64_t)ROWS * MIX * 2u,"prenorm delta qkv");
	uint16_t *f = (uint16_t *)Shared(&decays,(uint64_t)ROWS * W * 2u,"prenorm delta decay logits");
	uint16_t *bl = (uint16_t *)Shared(&betas,(uint64_t)ROWS * H * 2u,"prenorm delta beta logits");
	float *al = (float *)Shared(&alog,H * 4u,"prenorm delta a_log");
	float *db = (float *)Shared(&bias,W * 4u,"prenorm delta dt_bias");
	const float *prepared = (const float *)Shared(&scratch,SparkOpsChannelDeltaScratchBytes(ROWS,H,D),"prenorm delta scratch");
	SparkOpsSequences sequences;
	SparkDeltaParams params;
	Check clean, corrupted;
	uint32_t pass, row, head, i, side;
	(void)Shared(&out,(uint64_t)ROWS * W * 2u,"prenorm delta out");
	FillBf16(m,(uint64_t)ROWS * MIX,1.0);
	FillBf16(f,(uint64_t)ROWS * W,2.0);
	FillBf16(bl,(uint64_t)ROWS * H,2.0);
	for ( i = 0u; i < H; i++ )
		al[i] = (float)(Normal() * 0.5);
	for ( i = 0u; i < W; i++ )
		db[i] = (float)(Normal() * 0.5);
	memset(s,0,(size_t)2u * H * D * D * 4u);
	memset(&params,0,sizeof(params));
	params.rows = ROWS;
	params.sequences = 1u;
	params.key_heads = params.value_heads = H;
	params.key_dimension = params.value_dimension = D;
	params.mix_stride = MIX;
	params.key_offset = W;
	params.value_offset = 2u * W;
	params.gate_stride = W;
	params.beta_stride = H;
	params.output_stride = W;
	params.epsilon = 1e-6f;
	params.prenorm_epsilon = 1e-5f;
	params.minimum_log_decay = -5.0f;
	slot[0] = 1u;
	rb[0] = 0u;
	rb[1] = ROWS;
	memset(&sequences,0,sizeof(sequences));
	sequences.state_index = Whole(&index);
	sequences.row_begin = Whole(&begin);
	sequences.sequences = 1u;
	sequences.commit = 0u;
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted;
		memset(check,0,sizeof(*check));
		params.prenorm_epsilon = pass == 0u ? 1e-5f : 0.0f;
		if ( !Run(SparkOpsChannelDelta(&ops,queue,Whole(&state),&sequences,Whole(&mix),Whole(&decays),Whole(&betas),Whole(&alog),Whole(&bias),Whole(&scratch),
			Whole(&out),&params),"channel_delta prenorm") )
			break;
		for ( side = 0u; side < 2u; side++ )
			for ( row = 0u; row < ROWS; row++ )
				for ( head = 0u; head < H; head++ )
				{
					const uint16_t *x = m + (uint64_t)row * MIX + side * W + head * D;
					double square = 0.0, rounded[D], square2 = 0.0;
					for ( i = 0u; i < D; i++ )
						square += (double)Bf16(x[i]) * Bf16(x[i]);
					const double first = 1.0 / sqrt(square + 1e-5);
					for ( i = 0u; i < D; i++ )
					{
						rounded[i] = RoundBf16(Bf16(x[i]) * first);
						square2 += rounded[i] * rounded[i];
					}
					const double second = 1.0 / sqrt(square2 + 1e-6) * (side == 0u ? 1.0 / sqrt((double)D) : 1.0);
					for ( i = 0u; i < D; i++ )
					{
						const double y = rounded[i] * second;
						const double slack = FlipSlack(Bf16(x[i]) * first,Gamma(D) + FUNCTION_ERROR + 2.0 * UNIT_F32) * second;
						Observe(check,prepared[(uint64_t)side * ROWS * W + ((uint64_t)row * H + head) * D + i],y,
							slack + (Gamma(D) + 4.0 * FUNCTION_ERROR) * fabs(y) + 1e-30);
					}
				}
	}
	Report("channel_delta_prenorm","3 rows, 4 heads x 128, q and k normed twice",&clean,&corrupted,
		"bf16(x / sqrt(sum x^2 + 1e-5)) then / sqrt(sum + 1e-6) (q / sqrt 128): flip slack of the first rounding + (gamma_128 + 4*16 eps32) |y|; the control skips the first stage");
	SparkDeviceFree(&state);
	SparkDeviceFree(&index);
	SparkDeviceFree(&begin);
	SparkDeviceFree(&mix);
	SparkDeviceFree(&decays);
	SparkDeviceFree(&betas);
	SparkDeviceFree(&alog);
	SparkDeviceFree(&bias);
	SparkDeviceFree(&scratch);
	SparkDeviceFree(&out);
}

static void TestCausalConvOnce(uint32_t weight_f32)
{
	enum { CHANNELS = 4096, ROWS = 40 };
	SparkDeviceBuffer window, index, begin, input, weight, output;
	uint16_t *win = (uint16_t *)Shared(&window,(uint64_t)2u * CHANNELS * 4u * 2u,"conv once window");
	uint32_t *slot = (uint32_t *)Shared(&index,4u,"conv once slot");
	uint32_t *rb = (uint32_t *)Shared(&begin,8u,"conv once begin");
	uint16_t *in = (uint16_t *)Shared(&input,(uint64_t)ROWS * CHANNELS * 2u,"conv once input");
	void *w_bytes = Shared(&weight,CHANNELS * 4u * (weight_f32 != 0u ? 4u : 2u),"conv once weight");
	float *w = (float *)w_bytes;
	uint16_t *wb = (uint16_t *)w_bytes;
	uint16_t *out = (uint16_t *)Shared(&output,(uint64_t)ROWS * CHANNELS * 2u,"conv once output");
	SparkOpsSequences sequences;
	SparkConvParams params;
	Check clean, corrupted;
	uint32_t pass, row, c, tap;
	FillBf16(in,(uint64_t)ROWS * CHANNELS,1.0);
	for ( c = 0u; c < CHANNELS * 4u; c++ )
		if ( weight_f32 != 0u )
			w[c] = (float)(Normal() * 0.5);
		else
			wb[c] = ToBf16((float)(Normal() * 0.5));
	memset(&params,0,sizeof(params));
	params.channels = CHANNELS;
	params.row_stride = CHANNELS;
	params.sequences = 1u;
	params.kernel_taps = 4u;
	params.commit = 1u;
	params.weight_f32 = weight_f32;
	params.swish_once = weight_f32 != 0u ? 0u : 1u;
	memset(&sequences,0,sizeof(sequences));
	sequences.state_index = Whole(&index);
	sequences.row_begin = Whole(&begin);
	sequences.sequences = 1u;
	sequences.commit = 1u;
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted;
		const float saved = weight_f32 != 0u ? w[777u * 4u + 3u] : Bf16(wb[777u * 4u + 3u]);
		memset(check,0,sizeof(*check));
		memset(win,0,(size_t)2u * CHANNELS * 4u * 2u);
		slot[0] = 1u;
		rb[0] = 0u;
		rb[1] = ROWS;
		if ( pass == 1u )
		{
			if ( weight_f32 != 0u )
				w[777u * 4u + 3u] = saved + 1.0f;
			else
				wb[777u * 4u + 3u] = ToBf16(saved + 1.0f);
		}
		if ( !Run(SparkOpsCausalConv(&ops,queue,Whole(&window),&sequences,Whole(&input),Whole(&weight),Whole(&output),&params),"causal_conv once") )
			break;
		if ( weight_f32 != 0u )
			w[777u * 4u + 3u] = saved;
		else
			wb[777u * 4u + 3u] = ToBf16(saved);
		for ( row = 0u; row < ROWS; row++ )
			for ( c = 0u; c < CHANNELS; c++ )
			{
				double total = 0.0, magnitude = 0.0;
				for ( tap = 0u; tap < 4u; tap++ )
				{
					const double x = row + tap >= 3u ? Bf16(in[(uint64_t)(row + tap - 3u) * CHANNELS + c]) : 0.0;
					const double weight_value = weight_f32 != 0u ? (double)w[c * 4u + tap] : (double)Bf16(wb[c * 4u + tap]);
					total += x * weight_value;
					magnitude += fabs(x * weight_value);
				}
				const double y = Silu(total);
				Observe(check,Bf16(out[(uint64_t)row * CHANNELS + c]),y,UNIT_BF16 * fabs(y) + 2.0 * FUNCTION_ERROR * fabs(y) + 1.2 * Gamma(5u) * magnitude + 1e-30);
			}
	}
	Report(weight_f32 != 0u ? "causal_conv_silu_f32" : "causal_conv_silu_once",weight_f32 != 0u ? "4096 channels, 40 rows, f32 weights" :
		"4096 channels, 40 rows, bf16 weights, swish of the fp32 sum",&clean,&corrupted,
		"bf16(silu(sum x w)) with the fp32 sum unrounded: u|y| + 2*16 eps32 |y| + 1.2 gamma_5 sum|x w|");
	SparkDeviceFree(&window);
	SparkDeviceFree(&index);
	SparkDeviceFree(&begin);
	SparkDeviceFree(&input);
	SparkDeviceFree(&weight);
	SparkDeviceFree(&output);
}

static void TestChannelDelta(void)
{
	enum { H = 4, D = 128, W = H * D, MIX = 3 * W, FIRST = 200, SECOND = 3, ROWS = FIRST + SECOND };
	SparkDeviceBuffer state, index, begin, mix, decays, betas, alog, bias, scratch, out;
	float *s = (float *)Shared(&state,(uint64_t)2u * H * D * D * 4u,"channel delta state");
	uint32_t *slot = (uint32_t *)Shared(&index,4u,"channel delta slot");
	uint32_t *rb = (uint32_t *)Shared(&begin,8u,"channel delta begin");
	uint16_t *m = (uint16_t *)Shared(&mix,(uint64_t)ROWS * MIX * 2u,"channel delta qkv");
	uint16_t *f = (uint16_t *)Shared(&decays,(uint64_t)ROWS * W * 2u,"channel delta decay logits");
	uint16_t *bl = (uint16_t *)Shared(&betas,(uint64_t)ROWS * H * 2u,"channel delta beta logits");
	float *al = (float *)Shared(&alog,H * 4u,"channel delta a_log");
	float *db = (float *)Shared(&bias,W * 4u,"channel delta dt_bias");
	uint16_t *o = (uint16_t *)Shared(&out,(uint64_t)ROWS * W * 2u,"channel delta out");
	const float *prepared = (const float *)Shared(&scratch,SparkOpsChannelDeltaScratchBytes(ROWS,H,D),"channel delta scratch");
	DeltaReference ref;
	double *ref_out = (double *)malloc(W * sizeof(double)), *ref_tol = (double *)malloc(W * sizeof(double));
	SparkOpsSequences sequences;
	SparkDeltaParams params;
	Check clean, corrupted;
	uint32_t pass, row, i, mode;
	FillBf16(m,(uint64_t)ROWS * MIX,1.0);
	FillBf16(f,(uint64_t)ROWS * W,2.0);
	FillBf16(bl,(uint64_t)ROWS * H,2.0);
	for ( i = 0u; i < H; i++ )
		al[i] = (float)(Normal() * 0.5);
	for ( i = 0u; i < W; i++ )
		db[i] = (float)(Normal() * 0.5);
	ref.state = (double *)malloc((size_t)H * D * D * sizeof(double));
	ref.bound = (double *)malloc((size_t)H * D * sizeof(double));
	memset(&params,0,sizeof(params));
	params.sequences = 1u;
	params.key_heads = params.value_heads = H;
	params.key_dimension = params.value_dimension = D;
	params.mix_stride = MIX;
	params.key_offset = W;
	params.value_offset = 2u * W;
	params.gate_stride = W;
	params.beta_stride = H;
	params.output_stride = W;
	params.commit = 1u;
	params.epsilon = 1e-6f;
	params.minimum_log_decay = -5.0f;
	memset(&sequences,0,sizeof(sequences));
	sequences.state_index = Whole(&index);
	sequences.row_begin = Whole(&begin);
	sequences.sequences = 1u;
	sequences.commit = 1u;
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted;
		float saved[D];
		memcpy(saved,db + 3u * D,sizeof(saved));
		memset(check,0,sizeof(*check));
		memset(s,0,(size_t)2u * H * D * D * 4u);
		memset(ref.state,0,(size_t)H * D * D * sizeof(double));
		memset(ref.bound,0,(size_t)H * D * sizeof(double));
		slot[0] = 1u;
		for ( i = 0u; pass == 1u && i < D; i++ )
			db[3u * D + i] = saved[i] - 8.0f;
		params.rows = FIRST;
		rb[0] = 0u;
		rb[1] = FIRST;
		if ( !Run(SparkOpsChannelDelta(&ops,queue,Whole(&state),&sequences,Whole(&mix),Whole(&decays),Whole(&betas),Whole(&alog),Whole(&bias),Whole(&scratch),
			Whole(&out),&params),"channel_delta first") )
			break;
		params.rows = SECOND;
		rb[0] = 0u;
		rb[1] = SECOND;
		if ( !Run(SparkOpsChannelDelta(&ops,queue,Whole(&state),&sequences,SparkTensorSlice(Whole(&mix),(uint64_t)FIRST * MIX * 2u,(uint64_t)SECOND * MIX * 2u),
			SparkTensorSlice(Whole(&decays),(uint64_t)FIRST * W * 2u,(uint64_t)SECOND * W * 2u),SparkTensorSlice(Whole(&betas),(uint64_t)FIRST * H * 2u,
			(uint64_t)SECOND * H * 2u),Whole(&alog),Whole(&bias),Whole(&scratch),SparkTensorSlice(Whole(&out),(uint64_t)FIRST * W * 2u,(uint64_t)SECOND * W * 2u),
			&params),"channel_delta second") )
			break;
		memcpy(db + 3u * D,saved,sizeof(saved));
		for ( row = 0u; row < ROWS; row++ )
		{
			ChannelDeltaStep(&ref,m,f,bl,al,db,row,ref_out,ref_tol);
			for ( i = 0u; i < W; i++ )
				Observe(check,Bf16(o[(uint64_t)row * W + i]),ref_out[i],ref_tol[i]);
		}
	}
	Report("channel_delta_rule","4 heads x 128, per-channel decay, 200 rows then 3",&clean,&corrupted,
		"the gated_delta_rule bound with B_t = max(decay) B_{t-1} + (4 gamma_128 + 64*16 eps32)(max|S| + |v|)");
	for ( mode = SPARK_DELTA_BETA_DOUBLED; mode <= SPARK_DELTA_BETA_ROUNDED; mode++ )
	{
		const double doubled = mode == SPARK_DELTA_BETA_DOUBLED ? 2.0 : 1.0;
		for ( pass = 0u; pass < 2u; pass++ )
		{
			Check *check = pass == 0u ? &clean : &corrupted;
			const uint64_t poke = (uint64_t)FIRST * W + 2u * D + 77u;
			const uint16_t saved = f[poke];
			memset(check,0,sizeof(*check));
			if ( pass == 1u )
				f[poke] = ToBf16(Bf16(saved) + 3.0f);
			params.rows = SECOND;
			params.commit = sequences.commit = 0u;
			params.beta_mode = mode;
			rb[0] = 0u;
			rb[1] = SECOND;
			if ( !Run(SparkOpsChannelDelta(&ops,queue,Whole(&state),&sequences,SparkTensorSlice(Whole(&mix),(uint64_t)FIRST * MIX * 2u,(uint64_t)SECOND * MIX * 2u),
				SparkTensorSlice(Whole(&decays),(uint64_t)FIRST * W * 2u,(uint64_t)SECOND * W * 2u),SparkTensorSlice(Whole(&betas),(uint64_t)FIRST * H * 2u,
				(uint64_t)SECOND * H * 2u),Whole(&alog),Whole(&bias),Whole(&scratch),SparkTensorSlice(Whole(&out),(uint64_t)FIRST * W * 2u,(uint64_t)SECOND * W * 2u),
				&params),"channel_delta prepare") )
				break;
			f[poke] = saved;
			for ( row = 0u; row < SECOND; row++ )
			{
				for ( i = 0u; i < W; i++ )
				{
					const double expected = exp(-5.0 * Sigmoid(exp((double)al[i / D]) * ((double)Bf16(f[(uint64_t)(FIRST + row) * W + i]) + db[i])));
					Observe(check,prepared[(uint64_t)2u * SECOND * W + (uint64_t)row * W + i],expected,64.0 * FUNCTION_ERROR * expected);
				}
				for ( i = 0u; i < H; i++ )
				{
					const double sigmoid = Sigmoid(Bf16(bl[(uint64_t)(FIRST + row) * H + i]));
					Observe(check,prepared[(uint64_t)3u * SECOND * W + (uint64_t)row * H + i],doubled * RoundBf16(sigmoid),doubled * FlipSlack(sigmoid,4.0 * FUNCTION_ERROR));
				}
			}
		}
		Report("channel_delta_prepare",mode == SPARK_DELTA_BETA_DOUBLED ? "3 rows, 4 heads x 128, doubled beta" : "3 rows, 4 heads x 128, rounded beta",&clean,&corrupted,
			"decay exp(lower sigmoid(exp(a) (f + b))) to 64*16 eps32 relative; beta (2) bf16(sigmoid) to its flip slack within 4*16 eps32");
	}
	free(ref.state);
	free(ref.bound);
	free(ref_out);
	free(ref_tol);
	SparkDeviceFree(&state);
	SparkDeviceFree(&index);
	SparkDeviceFree(&begin);
	SparkDeviceFree(&mix);
	SparkDeviceFree(&decays);
	SparkDeviceFree(&betas);
	SparkDeviceFree(&alog);
	SparkDeviceFree(&bias);
	SparkDeviceFree(&scratch);
	SparkDeviceFree(&out);
}

typedef struct AttentionFixture
{
	SparkDeviceBuffer pool, table, sequence, positions, keys, values, query, gate, partial, output, sinks;
	SparkOpsPaged paged;
	uint32_t context;
	uint32_t pages;
} AttentionFixture;

enum { ATT_SLOTS = 64, ATT_MAX_DIM = 512 };
enum { ATT_DECODE = 0, ATT_PREFILL_WHOLE = 1, ATT_PREFILL_SPLIT = 2 };

typedef struct AttentionCase
{
	uint32_t heads;
	uint32_t kv;
	uint32_t dim;
	uint32_t qkv;
	uint32_t value_offset;
	uint32_t window;
	uint32_t gate;
	float scale;
	uint32_t separate;
	uint32_t vdim;
	uint32_t sinks;
} AttentionCase;

static AttentionCase att = { 24u, 4u, 256u, 14336u, 13312u, 0u, 1u, 1.0f / 16.0f, 0u, 0u, 0u };

static uint32_t AttVdim(void)
{
	return(att.vdim != 0u ? att.vdim : att.dim);
}

static void AttentionFill(AttentionFixture *f, uint32_t context, uint32_t sequences)
{
	SparkKvParams params;
	uint32_t *table, *sequence, *position, row, s, p;
	f->context = context;
	f->pages = (context + ATT_SLOTS - 1u) / ATT_SLOTS;
	Shared(&f->pool,(uint64_t)sequences * f->pages * ATT_SLOTS * att.kv * (att.dim + AttVdim()) * 2u,"attention pool");
	if ( att.sinks != 0u )
	{
		float *sink = (float *)Shared(&f->sinks,att.heads * sizeof(float),"attention sinks");
		for ( s = 0u; s < att.heads; s++ )
			sink[s] = (float)(2.0 * Normal());
	}
	table = (uint32_t *)Shared(&f->table,(uint64_t)sequences * f->pages * 4u,"attention table");
	for ( s = 0u; s < sequences; s++ )
		for ( p = 0u; p < f->pages; p++ )
			table[s * f->pages + p] = (sequences * f->pages - 1u) - (s * f->pages + p);
	sequence = (uint32_t *)Shared(&f->sequence,(uint64_t)sequences * context * 4u,"attention fill sequence");
	position = (uint32_t *)Shared(&f->positions,(uint64_t)sequences * context * 4u,"attention fill positions");
	FillBf16((uint16_t *)Shared(&f->keys,(uint64_t)sequences * context * att.kv * att.dim * 2u,"attention keys"),(uint64_t)sequences * context * att.kv * att.dim,1.0);
	FillBf16((uint16_t *)Shared(&f->values,(uint64_t)sequences * context * att.qkv * 2u,"attention values"),(uint64_t)sequences * context * att.qkv,1.0);
	for ( row = 0u; row < sequences * context; row++ )
	{
		sequence[row] = row / context;
		position[row] = row % context;
	}
	f->paged.pool = Whole(&f->pool);
	f->paged.page_table = Whole(&f->table);
	f->paged.sequence_of_row = Whole(&f->sequence);
	f->paged.positions = Whole(&f->positions);
	f->paged.page_slots = ATT_SLOTS;
	f->paged.pages_per_sequence = f->pages;
	f->paged.pool_pages = sequences * f->pages;
	f->paged.kv_heads = att.kv;
	memset(&params,0,sizeof(params));
	params.rows = sequences * context;
	params.kv_heads = att.kv;
	params.head_dimension = att.dim;
	params.page_slots = ATT_SLOTS;
	params.pages_per_sequence = f->pages;
	params.key_stride = att.kv * att.dim;
	params.value_stride = att.qkv;
	params.value_offset = att.value_offset;
	params.value_dimension = att.vdim;
	params.pool_pages = sequences * f->pages;
	Run(SparkOpsKvStore(&ops,queue,&f->paged,Whole(&f->keys),Whole(&f->values),&params),"kv_store");
}

static void AttentionFree(AttentionFixture *f)
{
	SparkDeviceFree(&f->pool);
	SparkDeviceFree(&f->table);
	SparkDeviceFree(&f->sequence);
	SparkDeviceFree(&f->positions);
	SparkDeviceFree(&f->keys);
	SparkDeviceFree(&f->values);
	if ( f->sinks.bytes != 0u )
		SparkDeviceFree(&f->sinks);
}

static double AttentionSlack(double value, double spread, double flips, double magnitude, uint32_t keys)
{
	const double attended = RoundBf16(value), absolute = 2.0 * spread + flips + Gamma(keys + 8.0) * magnitude + 4.0 * FUNCTION_ERROR * fabs(value);
	return(fabs(RoundBf16(value - absolute) - attended) > fabs(RoundBf16(value + absolute) - attended) ?
		fabs(RoundBf16(value - absolute) - attended) : fabs(RoundBf16(value + absolute) - attended));
}

static double AttentionValueWeight(const double *score, const double *slack, uint32_t base, uint32_t first, uint32_t key, uint32_t end, uint32_t prefill,
	double best, double *flip)
{
	const uint32_t partition = prefill == ATT_PREFILL_SPLIT ? SPARK_ATTENTION_PREFILL_PARTITION_KEYS : SPARK_ATTENTION_DECODE_PARTITION_KEYS;
	const uint32_t tile = key / SPARK_ATTENTION_BLOCK_KEYS * SPARK_ATTENTION_BLOCK_KEYS;
	const uint32_t start = prefill != 0u ? tile : key / partition * partition;
	const uint32_t begin = start > first ? start : first;
	const uint32_t partition_end = key / partition * partition + partition < end ? key / partition * partition + partition : end;
	const uint32_t stop = prefill == ATT_PREFILL_WHOLE ? end : partition_end;
	double peak = -INFINITY, peak_slack = 0.0, weight;
	uint32_t k;
	for ( k = begin; k < stop; k++ )
		if ( score[k - base] > peak )
		{
			peak = score[k - base];
			peak_slack = slack[k - base];
		}
	weight = exp(score[key - base] - peak);
	*flip = FlipSlack(weight,slack[key - base] + peak_slack + 2.0 * FUNCTION_ERROR) * exp(peak - best);
	return(RoundBf16(weight) * exp(peak - best));
}

static void AttentionReference(const AttentionFixture *f, const uint16_t *query, const uint16_t *gate, uint32_t sequence, uint32_t position,
	uint32_t head, uint32_t prefill, double *out, double *tolerance)
{
	const uint16_t *keys = (const uint16_t *)f->keys.host, *values = (const uint16_t *)f->values.host;
	const uint32_t kv = head / (att.heads / att.kv), length = position + 1u, low = att.window != 0u && length > att.window ? length - att.window : 0u;
	double *score = (double *)malloc(length * sizeof(double)), *slack = (double *)malloc(length * sizeof(double)), best = -INFINITY, total = 0.0;
	double *rounded = (double *)malloc(length * sizeof(double)), *flip = (double *)malloc(length * sizeof(double));
	const uint32_t vdim = AttVdim();
	const double sink = att.sinks != 0u ? ((const float *)f->sinks.host)[head] : -INFINITY;
	uint32_t j, d;
	for ( j = 0u; j < low; j++ )
		score[j] = slack[j] = 0.0;
	for ( j = low; j < length; j++ )
	{
		const uint16_t *k = keys + ((uint64_t)sequence * f->context + j) * att.kv * att.dim + kv * att.dim;
		double dot = 0.0, magnitude = 0.0;
		for ( d = 0u; d < att.dim; d++ )
		{
			dot += (double)Bf16(query[head * att.dim + d]) * Bf16(k[d]);
			magnitude += fabs((double)Bf16(query[head * att.dim + d]) * Bf16(k[d]));
		}
		score[j] = dot * att.scale;
		slack[j] = (Gamma(att.dim + 2.0) * magnitude * att.scale + 2.0 * FUNCTION_ERROR * (1.0 + fabs(score[j])));
		if ( score[j] > best )
			best = score[j];
	}
	if ( sink > best )
		best = sink;
	for ( j = low; j < length; j++ )
		rounded[j] = AttentionValueWeight(score,slack,0u,low,j,length,prefill,best,&flip[j]);
	for ( j = low; j < length; j++ )
	{
		score[j] = exp(score[j] - best);
		total += score[j];
	}
	if ( att.sinks != 0u )
		total += exp(sink - best);
	for ( d = 0u; d < vdim; d++ )
	{
		double value = 0.0, spread = 0.0, flips = 0.0, magnitude = 0.0;
		for ( j = low; j < length; j++ )
		{
			const double v = Bf16(values[((uint64_t)sequence * f->context + j) * att.qkv + att.value_offset + kv * vdim + d]);
			value += rounded[j] / total * v;
			magnitude += score[j] / total * fabs(v);
			spread += score[j] / total * fabs(v) * 2.0 * slack[j];
			flips += flip[j] / total * fabs(v);
		}
		const double sigmoid = att.gate != 0u ? Sigmoid(Bf16(gate[att.separate != 0u ? head * att.dim + d : head * 2u * att.dim + att.dim + d])) : 1.0;
		const double attended = RoundBf16(value), g = att.gate == SPARK_ATTENTION_GATE_SIGMOID_BF16 ? RoundBf16(sigmoid) : sigmoid;
		const double gate_slack = att.gate == SPARK_ATTENTION_GATE_SIGMOID_BF16 ? FlipSlack(sigmoid,2.0 * FUNCTION_ERROR) : 0.0;
		const double slack = AttentionSlack(value,spread,flips,magnitude,length);
		out[d] = attended * g;
		tolerance[d] = (att.gate != 0u ? UNIT_BF16 * fabs(out[d]) : 0.0) + g * slack + fabs(attended) * gate_slack + 4.0 * FUNCTION_ERROR * fabs(out[d]);
	}
	free(score);
	free(slack);
	free(rounded);
	free(flip);
}

static SparkAttentionParams AttentionParamsFor(const AttentionFixture *f, uint32_t rows, uint32_t sequences)
{
	SparkAttentionParams params;
	memset(&params,0,sizeof(params));
	params.rows = rows;
	params.heads = att.heads;
	params.kv_heads = att.kv;
	params.head_dimension = att.dim;
	params.page_slots = ATT_SLOTS;
	params.pages_per_sequence = f->pages;
	params.pool_pages = sequences * f->pages;
	params.query_stride = att.heads * att.dim;
	params.output_stride = att.heads * AttVdim();
	params.scale = att.scale;
	params.value_dimension = att.vdim;
	params.has_sinks = att.sinks;
	params.output_gate = att.gate;
	params.window = att.window;
	params.gate_stride = att.separate != 0u ? att.heads * att.dim : att.qkv;
	params.gate_offset = att.separate != 0u ? 0u : att.dim;
	params.gate_head_stride = (att.separate != 0u ? 1u : 2u) * att.dim;
	return(params);
}

static void TestAttention(uint32_t context, uint32_t rows, uint32_t prefill)
{
	AttentionFixture f;
	SparkAttentionParams params;
	uint16_t *query, *gate, *output;
	uint32_t *sequence, *position, row, head, d, pass;
	double ref[ATT_MAX_DIM], tolerance[ATT_MAX_DIM];
	Check clean, corrupted;
	char shape[192], window[24], values_text[32];
	const uint32_t sequences = prefill != 0u ? 2u : 1u, block_rows = SPARK_ATTENTION_BLOCK_ROWS(att.dim);
	const uint64_t blocks = (uint64_t)sequences * ((rows / sequences + block_rows - 1u) / block_rows) * att.heads;
	const uint32_t mode = prefill == 0u ? ATT_DECODE : blocks * 5u >= (uint64_t)SparkDeviceGetProperties()->compute_units * 8u ? ATT_PREFILL_WHOLE : ATT_PREFILL_SPLIT;
	memset(&f,0,sizeof(f));
	AttentionFill(&f,context,sequences);
	query = (uint16_t *)Shared(&f.query,(uint64_t)rows * att.heads * att.dim * 2u,"attention query");
	gate = (uint16_t *)Shared(&f.gate,(uint64_t)rows * att.qkv * 2u,"attention gate");
	output = (uint16_t *)Shared(&f.output,(uint64_t)rows * att.heads * AttVdim() * 2u,"attention output");
	Shared(&f.partial,SparkOpsAttentionScratchBytes(rows,att.heads,AttVdim(),context),"attention partial");
	const SparkTensor sinks = Whole(&f.sinks);
	FillBf16(query,(uint64_t)rows * att.heads * att.dim,att.scale < 0.5f ? 1.0 : 1.0 / 16.0);
	query[((uint64_t)(prefill != 0u ? rows / 2u : 0u) * att.heads + (att.heads / att.kv) * (att.kv - 1u)) * att.dim + 17u] = ToBf16(att.scale < 0.5f ? 1.0f : 0.25f);
	FillBf16(gate,(uint64_t)rows * att.qkv,1.0);
	SparkDeviceFree(&f.sequence);
	SparkDeviceFree(&f.positions);
	sequence = (uint32_t *)Shared(&f.sequence,rows * 4u,"attention sequence");
	position = (uint32_t *)Shared(&f.positions,rows * 4u,"attention positions");
	for ( row = 0u; row < rows; row++ )
	{
		sequence[row] = prefill != 0u ? (row < rows / 2u ? 0u : 1u) : 0u;
		position[row] = prefill != 0u ? context - (rows / 2u) + (row % (rows / 2u)) : (row == 0u ? context - 1u : (uint32_t)(NextRandom() % context));
	}
	f.paged.sequence_of_row = Whole(&f.sequence);
	f.paged.positions = Whole(&f.positions);
	params = AttentionParamsFor(&f,rows,sequences);
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted;
		uint16_t *keys = (uint16_t *)f.keys.host;
		const uint32_t poke_position = att.window != 0u && context > att.window ? context - 1u - att.window / 2u : (context - 1u) / 2u;
		const uint32_t poked_rows = context > 1u ? 2u : 1u, value_position = poke_position + poked_rows - 1u;
		const uint64_t poke = ((uint64_t)(sequences - 1u) * f.context + poke_position) * att.kv * att.dim + (att.kv - 1u) * att.dim + 17u;
		const uint16_t saved = keys[poke];
		const float probe = Bf16(query[((uint64_t)(prefill != 0u ? rows / 2u : 0u) * att.heads + (att.heads / att.kv) * (att.kv - 1u)) * att.dim + 17u]);
		SparkKvParams store;
		memset(check,0,sizeof(*check));
		uint16_t *values = (uint16_t *)f.values.host;
		const uint64_t value_poke = ((uint64_t)(sequences - 1u) * f.context + value_position) * att.qkv + att.value_offset + (att.kv - 1u) * AttVdim() + 17u;
		const uint16_t value_saved = values[value_poke];
		if ( pass == 1u )
		{
			keys[poke] = ToBf16(Bf16(saved) + (probe < 0.0f ? -64.0f : 64.0f));
			values[value_poke] = ToBf16(Bf16(value_saved) + 4.0f);
			memset(&store,0,sizeof(store));
			store.rows = poked_rows;
			store.kv_heads = att.kv;
			store.head_dimension = att.dim;
			store.page_slots = ATT_SLOTS;
			store.pages_per_sequence = f.pages;
			store.key_stride = att.kv * att.dim;
			store.value_stride = att.qkv;
			store.value_offset = att.value_offset;
			store.value_dimension = att.vdim;
			store.pool_pages = sequences * f.pages;
			{
				SparkDeviceBuffer one_sequence, one_position;
				SparkOpsPaged single = f.paged;
				const uint64_t first_row = (uint64_t)(sequences - 1u) * f.context + poke_position;
				uint32_t *poke_sequences = (uint32_t *)Shared(&one_sequence,2u * 4u,"poke sequence");
				uint32_t *poke_positions = (uint32_t *)Shared(&one_position,2u * 4u,"poke position");
				poke_sequences[0] = poke_sequences[1] = sequences - 1u;
				poke_positions[0] = poke_position;
				poke_positions[1] = poke_position + 1u;
				single.sequence_of_row = Whole(&one_sequence);
				single.positions = Whole(&one_position);
				Run(SparkOpsKvStore(&ops,queue,&single,SparkTensorSlice(Whole(&f.keys),first_row * att.kv * att.dim * 2u,(uint64_t)poked_rows * att.kv * att.dim * 2u),
					SparkTensorSlice(Whole(&f.values),first_row * att.qkv * 2u,(uint64_t)poked_rows * att.qkv * 2u),&store),"kv_store poke");
				SparkDeviceFree(&one_sequence);
				SparkDeviceFree(&one_position);
			}
			keys[poke] = saved;
			values[value_poke] = value_saved;
		}
		if ( !Run(SparkOpsAttention(&ops,queue,&f.paged,Whole(&f.query),Whole(&f.gate),att.sinks != 0u ? &sinks : 0,Whole(&f.partial),Whole(&f.output),&params,position,sequence),
			"attention") )
			break;
		for ( row = 0u; row < rows; row++ )
			for ( head = 0u; head < att.heads; head++ )
			{
				AttentionReference(&f,query + (uint64_t)row * att.heads * att.dim,gate + (uint64_t)row * params.gate_stride,sequence[row],position[row],head,mode,ref,
					tolerance);
				for ( d = 0u; d < AttVdim(); d++ )
					Observe(check,Bf16(output[((uint64_t)row * att.heads + head) * AttVdim() + d]),ref[d],tolerance[d]);
			}
	}
	window[0] = 0;
	if ( att.window != 0u )
		snprintf(window,sizeof(window),", window %u",att.window);
	snprintf(values_text,sizeof(values_text),", values %u%s",att.vdim,att.sinks != 0u ? ", sinks" : "");
	snprintf(shape,sizeof(shape),"%s rows %u, context %u, %u q / %u kv heads x %u%s%s",mode == ATT_DECODE ? "decode" : mode == ATT_PREFILL_WHOLE ? "prefill, one partition" :
		"prefill, split",rows,context,att.heads,att.kv,
		att.dim,window,att.vdim != 0u ? values_text : att.gate == SPARK_ATTENTION_GATE_SIGMOID_BF16 ? ", bf16 gate" :
		att.gate != 0u ? "" : ", no gate");
	Report(prefill != 0u ? "attention_prefill" : "attention_decode",shape,&clean,&corrupted,
		"u|y| + sigmoid(g) bf16 flip slack of o within e + |o| flip slack of a bf16 gate + 4*16 eps32 |y|; e = 2 sum p|v| 2 ds + gamma_L sum p|v|, ds = gamma_258 sum|q k|/16 + 2*16 eps32 (1+|s|)");
	AttentionFree(&f);
	SparkDeviceFree(&f.query);
	SparkDeviceFree(&f.gate);
	SparkDeviceFree(&f.partial);
	SparkDeviceFree(&f.output);
}


static void AttentionStoreRow(AttentionFixture *f, uint32_t source_row, uint32_t destination, SparkDeviceBuffer *one_sequence, SparkDeviceBuffer *one_position)
{
	SparkKvParams store;
	SparkOpsPaged single = f->paged;
	((uint32_t *)one_sequence->host)[0] = 0u;
	((uint32_t *)one_position->host)[0] = destination;
	single.tree = 0u;
	single.sequence_of_row = Whole(one_sequence);
	single.positions = single.slots = Whole(one_position);
	memset(&store,0,sizeof(store));
	store.rows = 1u;
	store.kv_heads = att.kv;
	store.head_dimension = att.dim;
	store.page_slots = ATT_SLOTS;
	store.pages_per_sequence = f->pages;
	store.key_stride = att.kv * att.dim;
	store.value_stride = att.qkv;
	store.value_offset = att.value_offset;
	store.value_dimension = att.vdim;
	store.pool_pages = f->pages;
	Run(SparkOpsKvStore(&ops,queue,&single,SparkTensorSlice(Whole(&f->keys),(uint64_t)source_row * att.kv * att.dim * 2u,(uint64_t)att.kv * att.dim * 2u),
		SparkTensorSlice(Whole(&f->values),(uint64_t)source_row * att.qkv * 2u,(uint64_t)att.qkv * 2u),&store),"kv_store tree row");
}

static void TestAttentionTree(void)
{
	enum { COMMITTED = 300, STRIDE_SLOTS = 4, CONTEXT = COMMITTED + 2 + 2 * STRIDE_SLOTS };
	static const uint32_t branches[TREE_ROWS] = { 0u, 0u, 0u, 0u, 1u, 1u, 2u };
	static const uint32_t fork_depths[TREE_ROWS] = { 0u, 0u, 0u, 0u, 2u, 2u, 1u };
	AttentionFixture f;
	SparkAttentionParams params;
	SparkDeviceBuffer slots, forks, offsets, chain_query, chain_gate, chain_output, one_sequence, one_position;
	uint16_t *query, *gate, *output, *cq, *cg, *co, *trunk;
	uint32_t *sequence, *position, *slot_table, *fork_table, *offset_table, row, pass, path, k;
	const uint32_t width = att.heads * AttVdim();
	Check clean, corrupted;
	att = (AttentionCase){ 24u, 4u, 256u, 14336u, 13312u, 0u, 1u, 1.0f / 16.0f, 0u, 0u, 0u };
	memset(&f,0,sizeof(f));
	AttentionFill(&f,CONTEXT,1u);
	query = (uint16_t *)Shared(&f.query,(uint64_t)TREE_ROWS * att.heads * att.dim * 2u,"attention tree query");
	gate = (uint16_t *)Shared(&f.gate,(uint64_t)TREE_ROWS * att.qkv * 2u,"attention tree gate");
	output = (uint16_t *)Shared(&f.output,(uint64_t)TREE_ROWS * width * 2u,"attention tree output");
	cq = (uint16_t *)Shared(&chain_query,(uint64_t)TREE_PATH_ROWS * att.heads * att.dim * 2u,"attention chain query");
	cg = (uint16_t *)Shared(&chain_gate,(uint64_t)TREE_PATH_ROWS * att.qkv * 2u,"attention chain gate");
	co = (uint16_t *)Shared(&chain_output,(uint64_t)TREE_PATH_ROWS * width * 2u,"attention chain output");
	trunk = (uint16_t *)malloc((size_t)TREE_PATH_ROWS * width * 2u);
	Shared(&f.partial,SparkOpsAttentionScratchBytes(TREE_ROWS,att.heads,AttVdim(),CONTEXT),"attention tree partial");
	(void)Shared(&one_sequence,4u,"attention tree one sequence");
	(void)Shared(&one_position,4u,"attention tree one position");
	FillBf16(query,(uint64_t)TREE_ROWS * att.heads * att.dim,1.0 / 16.0);
	FillBf16(gate,(uint64_t)TREE_ROWS * att.qkv,1.0);
	SparkDeviceFree(&f.sequence);
	SparkDeviceFree(&f.positions);
	sequence = (uint32_t *)Shared(&f.sequence,TREE_ROWS * 4u,"attention tree sequence");
	position = (uint32_t *)Shared(&f.positions,TREE_ROWS * 4u,"attention tree positions");
	slot_table = (uint32_t *)Shared(&slots,TREE_ROWS * 4u,"attention tree slots");
	fork_table = (uint32_t *)Shared(&forks,TREE_ROWS * 4u,"attention tree forks");
	offset_table = (uint32_t *)Shared(&offsets,TREE_ROWS * 4u,"attention tree offsets");
	for ( row = 0u; row < TREE_ROWS; row++ )
	{
		sequence[row] = 0u;
		position[row] = COMMITTED + tree_depths[row];
		slot_table[row] = COMMITTED + tree_depths[row] + branches[row] * STRIDE_SLOTS;
		fork_table[row] = branches[row] == 0u ? COMMITTED + tree_depths[row] + 1u : COMMITTED + fork_depths[row];
		offset_table[row] = branches[row] * STRIDE_SLOTS;
	}
	f.paged.sequence_of_row = Whole(&f.sequence);
	f.paged.positions = Whole(&f.positions);
	params = AttentionParamsFor(&f,TREE_ROWS,1u);
	params.row_exact = 1u;
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted;
		memset(check,0,sizeof(*check));
		f.paged.tree = 1u;
		f.paged.slots = Whole(&slots);
		f.paged.fork_positions = Whole(&forks);
		f.paged.slot_offsets = Whole(&offsets);
		params.rows = TREE_ROWS;
		if ( !Run(SparkOpsAttention(&ops,queue,&f.paged,Whole(&f.query),Whole(&f.gate),0,Whole(&f.partial),Whole(&f.output),&params,position,sequence),"attention tree") )
			break;
		f.paged.tree = 0u;
		for ( path = 0u; path < TREE_PATHS; path++ )
		{
			SparkOpsPaged chain = f.paged;
			uint32_t *chain_position = position;
			for ( k = 0u; k < tree_lengths[path]; k++ )
			{
				const uint32_t tree_row = tree_paths[path][k];
				AttentionStoreRow(&f,slot_table[tree_row],COMMITTED + k,&one_sequence,&one_position);
				memcpy(cq + (uint64_t)k * att.heads * att.dim,query + (uint64_t)tree_row * att.heads * att.dim,(size_t)att.heads * att.dim * 2u);
				memcpy(cg + (uint64_t)k * att.qkv,gate + (uint64_t)tree_row * att.qkv,(size_t)att.qkv * 2u);
				chain_position[k] = COMMITTED + k;
			}
			chain.slots = chain.positions;
			params.rows = tree_lengths[path];
			if ( !Run(SparkOpsAttention(&ops,queue,&chain,Whole(&chain_query),Whole(&chain_gate),0,Whole(&f.partial),Whole(&chain_output),&params,chain_position,sequence),
				"attention tree path") )
				break;
			for ( k = 0u; k < tree_lengths[path]; k++ )
			{
				AttentionStoreRow(&f,COMMITTED + k,COMMITTED + k,&one_sequence,&one_position);
				chain_position[k] = COMMITTED + tree_depths[k];
			}
			if ( path == 0u )
				memcpy(trunk,co,(size_t)TREE_PATH_ROWS * width * 2u);
			ObserveTreeRows(check,output,pass == 0u ? co : trunk,width,width,path,pass);
		}
	}
	Report("attention_decode tree","300 committed keys, a 7-row tree with two branches at stride 4, 24 q / 4 kv heads x 256",&clean,&corrupted,
		"a tree row equals the same row of its root path verified as a chain, bit for bit; the control compares branch rows with trunk rows of equal depth");
	free(trunk);
	AttentionFree(&f);
	SparkDeviceFree(&f.query);
	SparkDeviceFree(&f.gate);
	SparkDeviceFree(&f.partial);
	SparkDeviceFree(&f.output);
	SparkDeviceFree(&slots);
	SparkDeviceFree(&forks);
	SparkDeviceFree(&offsets);
	SparkDeviceFree(&chain_query);
	SparkDeviceFree(&chain_gate);
	SparkDeviceFree(&chain_output);
	SparkDeviceFree(&one_sequence);
	SparkDeviceFree(&one_position);
}

static void TestKvMove(void)
{
	enum { KV = 2, DIM = 128, CONTEXT = 200, MOVES = 2, WIDTH = KV * 2 * DIM };
	SparkDeviceBuffer pool, table, sequence, positions, keys, values, from, to;
	const uint32_t pages = (CONTEXT + ATT_SLOTS - 1u) / ATT_SLOTS;
	uint16_t *p = (uint16_t *)Shared(&pool,(uint64_t)pages * ATT_SLOTS * WIDTH * 2u,"move pool");
	uint32_t *t = (uint32_t *)Shared(&table,pages * 4u,"move table");
	uint32_t *seq = (uint32_t *)Shared(&sequence,CONTEXT * 4u,"move sequence");
	uint32_t *pos = (uint32_t *)Shared(&positions,CONTEXT * 4u,"move positions");
	uint16_t *k = (uint16_t *)Shared(&keys,(uint64_t)CONTEXT * KV * DIM * 2u,"move keys");
	uint16_t *v = (uint16_t *)Shared(&values,(uint64_t)CONTEXT * KV * DIM * 2u,"move values");
	uint32_t *src = (uint32_t *)Shared(&from,MOVES * 4u,"move sources");
	uint32_t *dst = (uint32_t *)Shared(&to,MOVES * 4u,"move destinations");
	SparkOpsPaged paged;
	SparkKvParams store, move;
	Check clean, corrupted;
	uint32_t pass, i, e;
	FillBf16(k,(uint64_t)CONTEXT * KV * DIM,1.0);
	FillBf16(v,(uint64_t)CONTEXT * KV * DIM,1.0);
	for ( i = 0u; i < pages; i++ )
		t[i] = pages - 1u - i;
	for ( i = 0u; i < CONTEXT; i++ )
	{
		seq[i] = 0u;
		pos[i] = i;
	}
	src[0] = 150u;
	src[1] = 190u;
	dst[0] = 101u;
	dst[1] = 102u;
	memset(&paged,0,sizeof(paged));
	paged.pool = Whole(&pool);
	paged.page_table = Whole(&table);
	paged.sequence_of_row = Whole(&sequence);
	paged.positions = paged.slots = Whole(&positions);
	paged.page_slots = ATT_SLOTS;
	paged.pages_per_sequence = pages;
	paged.pool_pages = pages;
	paged.kv_heads = KV;
	memset(&store,0,sizeof(store));
	store.rows = CONTEXT;
	store.kv_heads = KV;
	store.head_dimension = DIM;
	store.page_slots = ATT_SLOTS;
	store.pages_per_sequence = pages;
	store.key_stride = KV * DIM;
	store.value_stride = KV * DIM;
	store.pool_pages = pages;
	move = store;
	move.rows = MOVES;
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted;
		memset(check,0,sizeof(*check));
		if ( !Run(SparkOpsKvStore(&ops,queue,&paged,Whole(&keys),Whole(&values),&store),"kv_store before move") ||
			!Run(SparkOpsKvMove(&ops,queue,&paged,Whole(&from),Whole(&to),&move),"kv_move") )
			return;
		for ( i = 0u; i < MOVES; i++ )
		{
			const uint32_t expected_row = pass == 0u ? src[i] : src[i] - 1u;
			const uint64_t slot = ((uint64_t)t[dst[i] / ATT_SLOTS] * ATT_SLOTS + dst[i] % ATT_SLOTS) * WIDTH;
			const uint64_t source = ((uint64_t)t[src[i] / ATT_SLOTS] * ATT_SLOTS + src[i] % ATT_SLOTS) * WIDTH;
			for ( e = 0u; e < KV * DIM; e++ )
			{
				Observe(check,Bf16(p[slot + e]),Bf16(k[(uint64_t)expected_row * KV * DIM + e]),0.0);
				Observe(check,Bf16(p[slot + KV * DIM + e]),Bf16(v[(uint64_t)expected_row * KV * DIM + e]),0.0);
				Observe(check,Bf16(p[source + e]),Bf16(k[(uint64_t)src[i] * KV * DIM + e]),0.0);
			}
		}
	}
	Report("kv_move_paged","2 kv heads x 128, two slots moved down a reversed page table",&clean,&corrupted,
		"the destination slot holds the source slot's keys and values exactly and the source is untouched");
	SparkDeviceFree(&pool);
	SparkDeviceFree(&table);
	SparkDeviceFree(&sequence);
	SparkDeviceFree(&positions);
	SparkDeviceFree(&keys);
	SparkDeviceFree(&values);
	SparkDeviceFree(&from);
	SparkDeviceFree(&to);
}

static int AttentionPagesRun(AttentionFixture *f, uint32_t rows, const uint32_t *position, const uint32_t *sequence, uint32_t sequences,
	uint32_t *error)
{
	const SparkAttentionParams params = AttentionParamsFor(f,rows,sequences);
	SparkDeviceOpsTakeError(&ops,error);
	if ( !Run(SparkOpsAttention(&ops,queue,&f->paged,Whole(&f->query),Whole(&f->gate),0,Whole(&f->partial),Whole(&f->output),&params,position,sequence),
		"attention pages") )
		return(0);
	SparkDeviceOpsTakeError(&ops,error);
	return(1);
}

static void AttentionPagesExpect(const char *what, int ran, uint32_t error, uint32_t first, uint32_t last)
{
	if ( ran && error != 0u && error - 1u >= first && error - 1u <= last )
		printf("PASS attention_pages        %s raises the device error word for row %u\n",what,error - 1u);
	else
	{
		printf("FAIL attention_pages        %s: error word %u, expected a row in %u..%u\n",what,error,first,last);
		failures++;
	}
}

static void TestAttentionPages(void)
{
	enum { CONTEXT = 300, SEQUENCES = 2, PREFILL_ROWS = 64, BAD_PAGE = 2 };
	AttentionFixture f;
	SparkKvParams store;
	SparkDeviceBuffer one_sequence, one_position, decode_sequence, decode_position;
	uint32_t *sequence, *position, *table, row, error, saved;
	uint32_t *decode_rows[2];
	int ran;
	memset(&f,0,sizeof(f));
	AttentionFill(&f,CONTEXT,SEQUENCES);
	Shared(&f.query,(uint64_t)PREFILL_ROWS * att.heads * att.dim * 2u,"pages query");
	Shared(&f.gate,(uint64_t)PREFILL_ROWS * att.qkv * 2u,"pages gate");
	Shared(&f.output,(uint64_t)PREFILL_ROWS * att.heads * att.dim * 2u,"pages output");
	Shared(&f.partial,SparkOpsAttentionScratchBytes(PREFILL_ROWS,att.heads,att.dim,CONTEXT),"pages partial");
	FillBf16((uint16_t *)f.query.host,(uint64_t)PREFILL_ROWS * att.heads * att.dim,att.scale < 0.5f ? 1.0 : 1.0 / 16.0);
	FillBf16((uint16_t *)f.gate.host,(uint64_t)PREFILL_ROWS * att.qkv,1.0);
	SparkDeviceFree(&f.sequence);
	SparkDeviceFree(&f.positions);
	sequence = (uint32_t *)Shared(&f.sequence,PREFILL_ROWS * 4u,"pages sequence");
	position = (uint32_t *)Shared(&f.positions,PREFILL_ROWS * 4u,"pages positions");
	for ( row = 0u; row < PREFILL_ROWS; row++ )
	{
		sequence[row] = row < PREFILL_ROWS / 2u ? 0u : 1u;
		position[row] = CONTEXT - PREFILL_ROWS / 2u + row % (PREFILL_ROWS / 2u);
	}
	decode_rows[0] = (uint32_t *)Shared(&decode_sequence,SEQUENCES * 4u,"pages decode sequence");
	decode_rows[1] = (uint32_t *)Shared(&decode_position,SEQUENCES * 4u,"pages decode positions");
	for ( row = 0u; row < SEQUENCES; row++ )
	{
		decode_rows[0][row] = row;
		decode_rows[1][row] = CONTEXT - 1u;
	}
	table = (uint32_t *)f.table.host;
	f.paged.sequence_of_row = Whole(&f.sequence);
	f.paged.positions = Whole(&f.positions);
	ran = AttentionPagesRun(&f,PREFILL_ROWS,position,sequence,SEQUENCES,&error);
	if ( !ran || error != 0u )
	{
		printf("FAIL attention_pages        mapped pages raised the device error word (%u)\n",error);
		failures++;
	}
	saved = table[(SEQUENCES - 1u) * f.pages + BAD_PAGE];
	table[(SEQUENCES - 1u) * f.pages + BAD_PAGE] = SEQUENCES * f.pages;
	ran = AttentionPagesRun(&f,PREFILL_ROWS,position,sequence,SEQUENCES,&error);
	AttentionPagesExpect("prefill over an unmapped page",ran,error,PREFILL_ROWS / 2u,PREFILL_ROWS - 1u);
	f.paged.sequence_of_row = Whole(&decode_sequence);
	f.paged.positions = Whole(&decode_position);
	ran = AttentionPagesRun(&f,SEQUENCES,decode_rows[1],decode_rows[0],SEQUENCES,&error);
	AttentionPagesExpect("decode over an unmapped page",ran,error,SEQUENCES - 1u,SEQUENCES - 1u);
	memset(&store,0,sizeof(store));
	store.rows = 1u;
	store.kv_heads = att.kv;
	store.head_dimension = att.dim;
	store.page_slots = ATT_SLOTS;
	store.pages_per_sequence = f.pages;
	store.key_stride = att.kv * att.dim;
	store.value_stride = att.qkv;
	store.value_offset = att.value_offset;
	store.pool_pages = SEQUENCES * f.pages;
	{
		SparkOpsPaged single = f.paged;
		*(uint32_t *)Shared(&one_sequence,4u,"pages store sequence") = SEQUENCES - 1u;
		*(uint32_t *)Shared(&one_position,4u,"pages store position") = BAD_PAGE * ATT_SLOTS + 5u;
		single.sequence_of_row = Whole(&one_sequence);
		single.positions = Whole(&one_position);
		SparkDeviceOpsTakeError(&ops,&error);
		ran = Run(SparkOpsKvStore(&ops,queue,&single,SparkTensorSlice(Whole(&f.keys),0u,att.kv * att.dim * 2u),
			SparkTensorSlice(Whole(&f.values),0u,att.qkv * 2u),&store),"kv_store unmapped page");
		SparkDeviceOpsTakeError(&ops,&error);
		AttentionPagesExpect("a KV store into an unmapped page",ran,error,0u,0u);
		SparkDeviceFree(&one_sequence);
		SparkDeviceFree(&one_position);
	}
	table[(SEQUENCES - 1u) * f.pages + BAD_PAGE] = saved;
	ran = AttentionPagesRun(&f,SEQUENCES,decode_rows[1],decode_rows[0],SEQUENCES,&error);
	if ( !ran || error != 0u )
	{
		printf("FAIL attention_pages        the restored page table still raised the device error word (%u)\n",error);
		failures++;
	}
	else
		printf("PASS attention_pages        mapped pages raise nothing before and after the unmapped-page controls\n");
	decode_rows[1][0] = f.pages * ATT_SLOTS;
	{
		const SparkAttentionParams params = AttentionParamsFor(&f,SEQUENCES,SEQUENCES);
		const SparkStatus status = SparkOpsAttention(&ops,queue,&f.paged,Whole(&f.query),Whole(&f.gate),0,Whole(&f.partial),Whole(&f.output),&params,
			decode_rows[1],decode_rows[0]);
		if ( status == SPARK_STATUS_OK )
		{
			printf("FAIL attention_pages        a position past the sequence's pages was not refused\n");
			failures++;
			SparkDeviceQueueWait(queue,SPARK_DEVICE_WAIT_FOREVER);
		}
		else
			printf("PASS attention_pages        a position past the sequence's pages is refused before launch\n");
	}
	AttentionFree(&f);
	SparkDeviceFree(&f.query);
	SparkDeviceFree(&f.gate);
	SparkDeviceFree(&f.partial);
	SparkDeviceFree(&f.output);
	SparkDeviceFree(&decode_sequence);
	SparkDeviceFree(&decode_position);
}

static void TestSiluMul(uint32_t rows, double limit, uint32_t gate_limit)
{
	const uint32_t activation = !isfinite(limit) ? SPARK_GATED_SILU : gate_limit != 0u ? SPARK_GATED_SILU_GATE_LIMIT : SPARK_GATED_SILU_CLAMP;
	enum { DIM = 17408 };
	SparkDeviceBuffer input, output;
	uint16_t *in = (uint16_t *)Shared(&input,(uint64_t)rows * 2u * DIM * 2u,"silu input");
	uint16_t *out = (uint16_t *)Shared(&output,(uint64_t)rows * DIM * 2u,"silu output");
	SparkSiluMulParams params;
	Check clean, corrupted;
	char shape[64];
	uint32_t pass, row, i;
	FillBf16(in,(uint64_t)rows * 2u * DIM,gate_limit != 0u ? 9.0 : isfinite(limit) ? 3.0 : 2.0);
	memset(&params,0,sizeof(params));
	params.rows = rows;
	params.dimension = DIM;
	params.input_stride = 2u * DIM;
	params.output_stride = DIM;
	params.limit = (float)limit;
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted;
		const uint64_t poke = (uint64_t)(rows - 1u) * 2u * DIM + DIM + 4321u;
		const uint16_t saved = in[poke];
		memset(check,0,sizeof(*check));
		if ( pass == 1u )
			in[poke] = ToBf16(Bf16(saved) * -1.0f + 1.0f);
		if ( !Run(SparkOpsGatedMul(&ops,queue,Whole(&input),Whole(&output),&params,activation),"silu_mul") )
			break;
		in[poke] = saved;
		for ( row = 0u; row < rows; row++ )
			for ( i = 0u; i < DIM; i++ )
			{
				const double gate = Bf16(in[(uint64_t)row * 2u * DIM + i]), up = Bf16(in[(uint64_t)row * 2u * DIM + DIM + i]);
				const double y = (gate_limit != 0u ? Silu(fmin(gate,limit)) : fmin(Silu(gate),limit)) * fmin(fmax(up,-limit),limit);
				Observe(check,Bf16(out[(uint64_t)row * DIM + i]),y,UNIT_BF16 * fabs(y) + 3.0 * FUNCTION_ERROR * fabs(y));
			}
	}
	snprintf(shape,sizeof(shape),"rows %u, 17408 gate | 17408 up%s",rows,isfinite(limit) ? gate_limit != 0u ? ", gate limit 7" : ", limit 5" : "");
	Report(!isfinite(limit) ? "silu_mul" : gate_limit != 0u ? "silu_gate_limit_mul" : "silu_clamp_mul",shape,&clean,&corrupted,"u|y| + 3*16 eps32 |y|");
	SparkDeviceFree(&input);
	SparkDeviceFree(&output);
}

static void TestSituMul(uint32_t rows, float beta, float linear_beta)
{
	enum { DIM = 6144 };
	SparkDeviceBuffer input, output;
	uint16_t *in = (uint16_t *)Shared(&input,(uint64_t)rows * 2u * DIM * 2u,"situ input");
	uint16_t *out = (uint16_t *)Shared(&output,(uint64_t)rows * DIM * 2u,"situ output");
	SparkSiluMulParams params;
	Check clean, corrupted;
	char shape[64];
	uint32_t pass, row, i;
	FillBf16(in,(uint64_t)rows * 2u * DIM,12.0);
	memset(&params,0,sizeof(params));
	params.rows = rows;
	params.dimension = DIM;
	params.input_stride = 2u * DIM;
	params.output_stride = DIM;
	params.limit = beta;
	params.up_limit = linear_beta;
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted;
		const uint64_t poke = (uint64_t)(rows - 1u) * 2u * DIM + 777u;
		const uint16_t saved = in[poke];
		memset(check,0,sizeof(*check));
		if ( pass == 1u )
			in[poke] = ToBf16(Bf16(saved) * -1.0f + 2.0f);
		if ( !Run(SparkOpsGatedMul(&ops,queue,Whole(&input),Whole(&output),&params,SPARK_GATED_SITU),"situ_mul") )
			break;
		in[poke] = saved;
		for ( row = 0u; row < rows; row++ )
			for ( i = 0u; i < DIM; i++ )
			{
				const double gate = Bf16(in[(uint64_t)row * 2u * DIM + i]), up = Bf16(in[(uint64_t)row * 2u * DIM + DIM + i]);
				const double activated = beta * tanh(gate / beta) * Sigmoid(gate);
				const double y = activated * (linear_beta > 0.0f ? linear_beta * tanh(up / linear_beta) : up);
				Observe(check,Bf16(out[(uint64_t)row * DIM + i]),y,UNIT_BF16 * fabs(y) + 6.0 * FUNCTION_ERROR * fabs(y) + 1e-30);
			}
	}
	snprintf(shape,sizeof(shape),"rows %u, 6144 gate | 6144 up, beta %g, up beta %g",rows,beta,linear_beta);
	Report("situ_mul",shape,&clean,&corrupted,"bf16(b tanh(g/b) sigmoid(g) . c tanh(u/c)): u|y| + 6*16 eps32 |y|");
	SparkDeviceFree(&input);
	SparkDeviceFree(&output);
}

static void TestAttnRes(uint32_t rows, uint32_t sources)
{
	enum { DIM = 7168, STRIDE = 16 };
	const uint64_t bank_elements = (uint64_t)(sources > 1u ? sources - 1u : 1u) * rows * DIM;
	SparkDeviceBuffer bank, partial, weight, scores, output;
	uint16_t *bv = (uint16_t *)Shared(&bank,bank_elements * 2u,"attnres bank");
	uint16_t *pv = (uint16_t *)Shared(&partial,(uint64_t)rows * DIM * 2u,"attnres partial");
	uint16_t *wv = (uint16_t *)Shared(&weight,DIM * 2u,"attnres weight");
	float *sv = (float *)Shared(&scores,(uint64_t)rows * STRIDE * 4u,"attnres scores");
	uint16_t *ov = (uint16_t *)Shared(&output,(uint64_t)rows * DIM * 2u,"attnres output");
	SparkAttnResParams params;
	Check clean, corrupted, mix_clean, mix_corrupted;
	char shape[64];
	uint32_t pass, row, source, i, strongest = 0u;
	FillBf16(bv,bank_elements,3.0);
	FillBf16(pv,(uint64_t)rows * DIM,1.5);
	FillBf16(wv,DIM,0.05);
	for ( i = 1u; i < DIM; i++ )
		if ( fabs(Bf16(wv[i])) > fabs(Bf16(wv[strongest])) )
			strongest = i;
	memset(&params,0,sizeof(params));
	params.rows = rows;
	params.sources = sources;
	params.dimension = DIM;
	params.score_stride = STRIDE;
	params.epsilon = 1e-5f;
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted, *mix_check = pass == 0u ? &mix_clean : &mix_corrupted;
		const uint64_t poke = (uint64_t)(rows - 1u) * DIM + strongest;
		const uint16_t saved = pv[poke];
		float device_scores[STRIDE];
		memset(check,0,sizeof(*check));
		memset(mix_check,0,sizeof(*mix_check));
		if ( pass == 1u )
			pv[poke] = ToBf16(Bf16(saved) + 64.0f);
		if ( !Run(SparkOpsAttnResScore(&ops,queue,Whole(&bank),Whole(&partial),Whole(&weight),Whole(&scores),&params),"attnres_score") )
			break;
		if ( pass == 1u )
			sv[(uint64_t)(rows - 1u) * STRIDE] += 3.0f;
		if ( !Run(SparkOpsAttnResMix(&ops,queue,Whole(&bank),Whole(&partial),Whole(&scores),Whole(&output),&params),"attnres_mix") )
			break;
		if ( pass == 1u )
			sv[(uint64_t)(rows - 1u) * STRIDE] -= 3.0f;
		pv[poke] = saved;
		for ( row = 0u; row < rows; row++ )
		{
			double weights[STRIDE], maximum = -INFINITY, sum = 0.0;
			for ( source = 0u; source < sources; source++ )
			{
				const uint16_t *values = source + 1u == sources ? pv + (uint64_t)row * DIM : bv + ((uint64_t)source * rows + row) * DIM;
				double square = 0.0, dot = 0.0, magnitude = 0.0;
				for ( i = 0u; i < DIM; i++ )
					square += (double)Bf16(values[i]) * Bf16(values[i]);
				const double inverse = 1.0 / sqrt(square / DIM + 1e-5);
				for ( i = 0u; i < DIM; i++ )
				{
					dot += Bf16(values[i]) * inverse * Bf16(wv[i]);
					magnitude += fabs(Bf16(values[i]) * inverse * Bf16(wv[i]));
				}
				device_scores[source] = sv[(uint64_t)row * STRIDE + source];
				Observe(check,device_scores[source],dot,(Gamma(DIM) + FUNCTION_ERROR + 4.0 * UNIT_F32) * magnitude + Gamma(DIM) * fabs(dot) + 1e-30);
				maximum = fmax(maximum,device_scores[source]);
			}
			for ( source = 0u; source < sources; source++ )
			{
				weights[source] = exp((double)device_scores[source] - maximum);
				sum += weights[source];
			}
			for ( i = 0u; i < DIM; i++ )
			{
				double y = 0.0, magnitude = 0.0;
				for ( source = 0u; source < sources; source++ )
				{
					const uint16_t *values = source + 1u == sources ? pv + (uint64_t)row * DIM : bv + ((uint64_t)source * rows + row) * DIM;
					y += weights[source] / sum * Bf16(values[i]);
					magnitude += weights[source] / sum * fabs((double)Bf16(values[i]));
				}
				Observe(mix_check,Bf16(ov[(uint64_t)row * DIM + i]),y,UNIT_BF16 * fabs(y) + (2.0 * sources * FUNCTION_ERROR + Gamma(sources + 2u)) * magnitude + 1e-30);
			}
		}
	}
	snprintf(shape,sizeof(shape),"rows %u, %u sources x 7168",rows,sources);
	Report("attnres_score",shape,&clean,&corrupted,"sum (v r) w in FP32: (gamma_7168 + 16 eps32 + 4 u32) sum|v r w| + gamma_7168 |s|");
	Report("attnres_mix",shape,&mix_clean,&mix_corrupted,"bf16(sum softmax(s) v) from the device scores: u|y| + (2*16 n + gamma_(n+2)) eps32 sum|w v|");
	SparkDeviceFree(&bank);
	SparkDeviceFree(&partial);
	SparkDeviceFree(&weight);
	SparkDeviceFree(&scores);
	SparkDeviceFree(&output);
}

static void TestAddRows(uint32_t rows)
{
	enum { DIM = 5120 };
	SparkDeviceBuffer hidden, addend;
	uint16_t *h = (uint16_t *)Shared(&hidden,(uint64_t)rows * DIM * 2u,"add hidden");
	uint16_t *a = (uint16_t *)Shared(&addend,(uint64_t)rows * DIM * 2u,"add addend");
	uint16_t *original = (uint16_t *)malloc((size_t)rows * DIM * 2u);
	Check clean, corrupted;
	char shape[64];
	uint32_t pass, i;
	FillBf16(h,(uint64_t)rows * DIM,4.0);
	FillBf16(a,(uint64_t)rows * DIM,1.0);
	memcpy(original,h,(size_t)rows * DIM * 2u);
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted;
		memset(check,0,sizeof(*check));
		memcpy(h,original,(size_t)rows * DIM * 2u);
		if ( pass == 1u )
			a[(uint64_t)(rows - 1u) * DIM + 11u] = ToBf16(Bf16(a[(uint64_t)(rows - 1u) * DIM + 11u]) + 2.0f);
		if ( !Run(SparkOpsAddRows(&ops,queue,Whole(&hidden),Whole(&addend),rows,DIM,DIM,DIM),"add_rows") )
			break;
		if ( pass == 1u )
			a[(uint64_t)(rows - 1u) * DIM + 11u] = ToBf16(Bf16(a[(uint64_t)(rows - 1u) * DIM + 11u]) - 2.0f);
		for ( i = 0u; i < rows * DIM; i++ )
			Observe(check,Bf16(h[i]),Bf16(ToBf16(Bf16(original[i]) + Bf16(a[i]))),0.0);
	}
	snprintf(shape,sizeof(shape),"rows %u, dim 5120",rows);
	Report("add_rows",shape,&clean,&corrupted,"exact: bf16(fp32 sum of two bf16 values) is emulated on the host");
	free(original);
	SparkDeviceFree(&hidden);
	SparkDeviceFree(&addend);
}

static void TestLogprob(uint32_t rows)
{
	enum { VOCAB = 248320 };
	SparkDeviceBuffer logits, targets, result, argmax;
	float *l = (float *)Shared(&logits,(uint64_t)rows * VOCAB * 4u,"logprob logits");
	uint32_t *t = (uint32_t *)Shared(&targets,rows * 4u,"logprob targets");
	float *r = (float *)Shared(&result,rows * 16u,"logprob result");
	uint32_t *a = (uint32_t *)Shared(&argmax,rows * 4u,"logprob argmax");
	SparkLogprobParams params;
	Check clean, corrupted;
	char shape[64];
	uint32_t pass, row, i;
	for ( i = 0u; i < rows * VOCAB; i++ )
		l[i] = (float)(Normal() * 3.0);
	for ( row = 0u; row < rows; row++ )
	{
		t[row] = (uint32_t)(NextRandom() % VOCAB);
		l[(uint64_t)row * VOCAB + 1000u + row] = 30.0f;
		l[(uint64_t)row * VOCAB + 2000u + row] = 30.0f;
	}
	memset(&params,0,sizeof(params));
	params.rows = rows;
	params.vocabulary = VOCAB;
	params.logit_stride = VOCAB;
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted;
		const uint64_t poke = (uint64_t)(rows - 1u) * VOCAB + 77777u;
		const float saved = l[poke];
		memset(check,0,sizeof(*check));
		if ( pass == 1u )
			l[poke] = 31.0f;
		if ( !Run(SparkOpsLogprob(&ops,queue,Whole(&logits),Whole(&targets),Whole(&result),Whole(&argmax),&params),"logprob") )
			break;
		l[poke] = saved;
		for ( row = 0u; row < rows; row++ )
		{
			const float *values = l + (uint64_t)row * VOCAB;
			double best = -INFINITY, total = 0.0;
			uint32_t best_index = 0u;
			for ( i = 0u; i < VOCAB; i++ )
				if ( values[i] > best )
				{
					best = values[i];
					best_index = i;
				}
			for ( i = 0u; i < VOCAB; i++ )
				total += exp(values[i] - best);
			const double normalizer = best + log(total), tolerance = Gamma(VOCAB) + 4.0 * FUNCTION_ERROR * (1.0 + fabs(normalizer));
			Observe(check,r[row * 4u + 1u],normalizer,tolerance);
			Observe(check,r[row * 4u + 2u],values[t[row]] - normalizer,tolerance + UNIT_F32 * fabs(values[t[row]]));
			Observe(check,a[row],best_index,0.0);
		}
	}
	snprintf(shape,sizeof(shape),"rows %u, vocabulary 248320, tied maximum",rows);
	Report("logprob_rows",shape,&clean,&corrupted,"log-normalizer within gamma_V + 4*16 eps32 (1+|lse|); argmax exact with the lowest index on ties");
	SparkDeviceFree(&logits);
	SparkDeviceFree(&targets);
	SparkDeviceFree(&result);
	SparkDeviceFree(&argmax);
}

static double MinifloatNearest(double value, uint32_t mantissa_bits, int minimum_exponent, int maximum_exponent, double maximum)
{
	const double magnitude = fabs(value);
	double best = 0.0, gap = INFINITY;
	uint32_t best_code = 0u, code = 0u;
	int exponent;
	uint32_t mantissa;
	for ( exponent = minimum_exponent - 1; exponent <= maximum_exponent; exponent++ )
		for ( mantissa = 0u; mantissa < (1u << mantissa_bits); mantissa++, code++ )
		{
			const double grid = exponent < minimum_exponent ? ldexp((double)mantissa,minimum_exponent - (int)mantissa_bits) :
				ldexp(1.0 + (double)mantissa / (double)(1u << mantissa_bits),exponent);
			if ( grid > maximum )
				continue;
			if ( fabs(grid - magnitude) < gap || (fabs(grid - magnitude) == gap && (code & 1u) == 0u) )
			{
				gap = fabs(grid - magnitude);
				best = grid;
				best_code = code;
			}
		}
	(void)best_code;
	return(value < 0.0 || (value == 0.0 && signbit(value)) ? -best : best);
}

static double E4m3Nearest(double value)
{
	return(MinifloatNearest(value,3u,-6,8,448.0));
}

static double E2m1Nearest(double value)
{
	return(MinifloatNearest(value,1u,0,2,6.0));
}

static float Pow2Ceil(float value)
{
	int exponent;
	const float mantissa = frexpf(value,&exponent);
	return(mantissa == 0.5f ? value : ldexpf(1.0f,exponent));
}

static float QdqScale(const uint16_t *input, uint32_t format, uint32_t size)
{
	float amax = 0.0f;
	uint32_t i;
	for ( i = 0u; i < size; i++ )
		amax = fmaxf(amax,fabsf(Bf16(input[i])));
	if ( format == SPARK_QDQ_FP8 )
		return(Pow2Ceil(fmaxf(amax,1e-4f) * (1.0f / 448.0f)));
	if ( format == SPARK_QDQ_FP4 )
		return((float)E4m3Nearest((double)(fmaxf(amax,6.0f * 0.001953125f) / 6.0f)));
	return(Pow2Ceil(fmaxf(amax,6.0f * 1.1754943508222875e-38f) * (1.0f / 6.0f)));
}

static double GridMidpoint(double value, uint32_t format)
{
	const double maximum = format == SPARK_QDQ_FP8 ? 448.0 : 6.0, magnitude = fabs(value);
	const double low = format == SPARK_QDQ_FP8 ? E4m3Nearest(magnitude) : E2m1Nearest(magnitude);
	double high = low, probe = low;
	while ( high == low && probe < maximum )
	{
		probe = probe == 0.0 ? 1e-6 : probe * 1.0009765625;
		high = format == SPARK_QDQ_FP8 ? E4m3Nearest(probe) : E2m1Nearest(probe);
	}
	return(high > low ? 0.5 * (low + high) * (value < 0.0 ? -1.0 : 1.0) : 0.0);
}

static void QdqReference(const uint16_t *input, uint32_t format, uint32_t size, double *out)
{
	const float scale = QdqScale(input,format,size);
	uint32_t i;
	for ( i = 0u; i < size; i++ )
	{
		const float maximum = format == SPARK_QDQ_FP8 ? 448.0f : 6.0f, v = fminf(fmaxf(Bf16(input[i]) / scale,-maximum),maximum);
		const double rounded = format == SPARK_QDQ_FP8 ? E4m3Nearest(v) : E2m1Nearest(v);
		out[i] = RoundBf16(rounded * scale);
	}
}

static void TestBlockQdq(uint32_t format, uint32_t rows, uint32_t width)
{
	const uint32_t size = SPARK_QDQ_BLOCK(format), stride = width + 64u;
	SparkDeviceBuffer input, output;
	uint16_t *iv = (uint16_t *)Shared(&input,(uint64_t)rows * stride * 2u,"qdq input");
	uint16_t *ov = (uint16_t *)Shared(&output,(uint64_t)rows * width * 2u,"qdq output");
	SparkQdqParams params;
	Check clean, corrupted;
	char shape[112];
	double expected[32];
	uint32_t pass, row, block, i, ties = 0u;
	for ( row = 0u; row < rows; row++ )
		for ( block = 0u; block < width / size; block++ )
		{
			uint16_t *x = iv + (uint64_t)row * stride + block * size;
			const double magnitude = ldexp(1.0,(int)(NextRandom() % 24u) - 16);
			for ( i = 0u; i < size; i++ )
				x[i] = ToBf16((float)(Normal() * magnitude));
			if ( block % 3u == 1u )
			{
				const float scale = QdqScale(x,format,size);
				float amax = 0.0f;
				for ( i = 0u; i < size; i++ )
					amax = fmaxf(amax,fabsf(Bf16(x[i])));
				for ( i = 1u; i < size; i += 3u )
				{
					const double middle = GridMidpoint(Bf16(x[i]) / scale,format) * scale;
					if ( middle != 0.0 && fabs(middle) < amax && Bf16(ToBf16((float)middle)) == middle )
					{
						x[i] = ToBf16((float)middle);
						ties++;
					}
				}
			}
		}
	memset(&params,0,sizeof(params));
	params.rows = rows;
	params.width = width;
	params.input_stride = stride;
	params.output_stride = width;
	params.format = format;
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted;
		const uint64_t poke = (uint64_t)(rows - 1u) * stride + size + 3u;
		const uint16_t saved = iv[poke];
		memset(check,0,sizeof(*check));
		if ( pass == 1u )
			iv[poke] = ToBf16(Bf16(saved) * 64.0f + 1.0f);
		if ( !Run(SparkOpsBlockQdq(&ops,queue,Whole(&input),Whole(&output),&params),"block_qdq") )
			break;
		iv[poke] = saved;
		for ( row = 0u; row < rows; row++ )
			for ( block = 0u; block < width / size; block++ )
			{
				QdqReference(iv + (uint64_t)row * stride + block * size,format,size,expected);
				for ( i = 0u; i < size; i++ )
					Observe(check,Bf16(ov[(uint64_t)row * width + block * size + i]),expected[i],0.0);
			}
	}
	snprintf(shape,sizeof(shape),"rows %u x %u, %s, %u ties",rows,width,format == SPARK_QDQ_FP8 ? "fp8 e4m3, power-of-two scale per 32" :
		format == SPARK_QDQ_FP4 ? "fp4 e2m1, e4m3 scale per 16" : "fp4 e2m1, power-of-two scale per 32",ties);
	Report("block_qdq",shape,&clean,&corrupted,"exact: nearest grid value, ties to the even code, against an enumerated e4m3 / e2m1 grid");
	SparkDeviceFree(&input);
	SparkDeviceFree(&output);
}

static void TestRouteSqrtSoftplus(uint32_t rows)
{
	enum { EXPERTS = 384u, TOP = 6u };
	SparkDeviceBuffer logits, bias, experts, weights;
	float *lv = (float *)Shared(&logits,(uint64_t)rows * EXPERTS * 4u,"sqrt softplus route logits");
	float *bv = (float *)Shared(&bias,EXPERTS * 4u,"sqrt softplus route bias");
	uint32_t *ev = (uint32_t *)Shared(&experts,(uint64_t)rows * TOP * 4u,"sqrt softplus route experts");
	float *wv = (float *)Shared(&weights,(uint64_t)rows * TOP * 4u,"sqrt softplus route weights");
	SparkRouteParams route;
	Check clean, corrupted;
	char shape[64];
	uint32_t pass, row, pick, expert;
	for ( row = 0u; row < rows * EXPERTS; row++ )
		lv[row] = (float)(Normal() * 3.0 + (row % 97u == 0u ? 25.0 : 0.0));
	for ( row = 0u; row < EXPERTS; row++ )
		bv[row] = (float)(Normal() * 0.3);
	memset(&route,0,sizeof(route));
	route.rows = rows;
	route.experts = EXPERTS;
	route.top_k = TOP;
	route.width = 1u;
	route.logit_stride = EXPERTS;
	route.scale = 1.5f;
	route.tree_sum = 1u;
	route.score = SPARK_ROUTE_SCORE_SQRT_SOFTPLUS;
	if ( Run(SparkOpsRouteSigmoid(&ops,queue,Whole(&logits),Whole(&bias),Whole(&experts),Whole(&weights),&route),"route_sqrt_softplus") )
		for ( pass = 0u; pass < 2u; pass++ )
		{
			Check *check = pass == 0u ? &clean : &corrupted;
			memset(check,0,sizeof(*check));
			for ( row = 0u; row < rows; row++ )
			{
				double score[EXPERTS], selection[EXPERTS], total = 0.0;
				uint32_t chosen[TOP];
				for ( expert = 0u; expert < EXPERTS; expert++ )
				{
					const double z = lv[(uint64_t)row * EXPERTS + expert];
					score[expert] = sqrt(z > 20.0 ? z : log1p(exp(z)));
					selection[expert] = (double)(float)score[expert] + (pass == 0u ? bv[expert] : 0.0);
				}
				for ( pick = 0u; pick < TOP; pick++ )
				{
					uint32_t best = 0u;
					for ( expert = 1u; expert < EXPERTS; expert++ )
						if ( selection[expert] > selection[best] )
							best = expert;
					chosen[pick] = best;
					selection[best] = -INFINITY;
					total += score[best];
				}
				for ( pick = 0u; pick < TOP; pick++ )
				{
					const double weight = score[chosen[pick]] / total * 1.5;
					Observe(check,(double)ev[row * TOP + pick],(double)chosen[pick],0.0);
					Observe(check,wv[row * TOP + pick],weight,8.0 * FUNCTION_ERROR * weight);
				}
			}
		}
	snprintf(shape,sizeof(shape),"rows %u, 384 experts, top 6, sqrt softplus, tree sum",rows);
	Report("route_sqrt_softplus",shape,&clean,&corrupted,"experts exact, weights to 8*16 eps32 relative; the control routes without the bias");
	SparkDeviceFree(&logits);
	SparkDeviceFree(&bias);
	SparkDeviceFree(&experts);
	SparkDeviceFree(&weights);
}

static double SignedSqrtGate(double dot, double left, double right, double width, double epsilon)
{
	const double scaled = dot / sqrt(left / width + epsilon) / sqrt(right / width + epsilon) / sqrt(width);
	const double magnitude = sqrt(fmax(fabs(scaled),1e-6));
	return(Sigmoid(scaled < 0.0 ? -magnitude : magnitude));
}

static void TestStreamKeyGate(uint32_t rows)
{
	enum { STREAMS = 4u, WIDTH = 5120u };
	const double epsilon = 1e-20;
	SparkDeviceBuffer streams, kv, query, key;
	uint16_t *sv = (uint16_t *)Shared(&streams,(uint64_t)rows * STREAMS * WIDTH * 2u,"key gate streams");
	uint16_t *kvv = (uint16_t *)Shared(&kv,(uint64_t)rows * (STREAMS + 1u) * WIDTH * 2u,"key gate kv");
	uint16_t *qw = (uint16_t *)Shared(&query,(uint64_t)STREAMS * WIDTH * 2u,"key gate query weight");
	uint16_t *kw = (uint16_t *)Shared(&key,(uint64_t)STREAMS * WIDTH * 2u,"key gate key weight");
	uint16_t *before = (uint16_t *)malloc((size_t)rows * STREAMS * WIDTH * 2u);
	SparkGateParams params;
	Check clean, corrupted;
	char shape[64];
	uint32_t pass, row, stream, d;
	FillBf16(before,(uint64_t)rows * STREAMS * WIDTH,1.0);
	FillBf16(kvv,(uint64_t)rows * (STREAMS + 1u) * WIDTH,1.0);
	FillBf16(qw,(uint64_t)STREAMS * WIDTH,0.3);
	FillBf16(kw,(uint64_t)STREAMS * WIDTH,0.3);
	for ( d = 0u; d < WIDTH; d++ )
		kvv[d] = ToBf16(Bf16(kvv[d]) + 2.0f * Bf16(before[d]) * (Bf16(qw[d]) >= 0.0f ? 1.0f : -1.0f));
	memset(&params,0,sizeof(params));
	params.rows = rows;
	params.streams = STREAMS;
	params.width = WIDTH;
	params.epsilon = (float)epsilon;
	params.floor = 1e-6f;
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted;
		const uint64_t poke = (uint64_t)(rows - 1u) * (STREAMS + 1u) * WIDTH + 2u * WIDTH + 700u;
		const uint16_t saved = kvv[poke];
		memset(check,0,sizeof(*check));
		memcpy(sv,before,(size_t)rows * STREAMS * WIDTH * 2u);
		if ( pass == 1u )
			kvv[poke] = ToBf16(Bf16(saved) + 64.0f);
		if ( !Run(SparkOpsStreamKeyGate(&ops,queue,Whole(&streams),Whole(&kv),Whole(&query),Whole(&key),&params),"stream_key_gate") )
			break;
		kvv[poke] = saved;
		for ( row = 0u; row < rows; row++ )
			for ( stream = 0u; stream < STREAMS; stream++ )
			{
				const uint16_t *h = before + ((uint64_t)row * STREAMS + stream) * WIDTH, *k = kvv + ((uint64_t)row * (STREAMS + 1u) + stream) * WIDTH;
				const uint16_t *v = kvv + ((uint64_t)row * (STREAMS + 1u) + STREAMS) * WIDTH;
				double dot = 0.0, dot_magnitude = 0.0, left = 0.0, right = 0.0, gate, gate_error = 0.0;
				for ( d = 0u; d < WIDTH; d++ )
				{
					const double w = (double)(float)((double)Bf16(qw[stream * WIDTH + d]) * Bf16(kw[stream * WIDTH + d]));
					dot += Bf16(h[d]) * w * Bf16(k[d]);
					dot_magnitude += fabs(Bf16(h[d]) * w * Bf16(k[d]));
					left += (double)Bf16(h[d]) * Bf16(h[d]);
					right += (double)Bf16(k[d]) * Bf16(k[d]);
				}
				gate = SignedSqrtGate(dot,left,right,WIDTH,epsilon);
				{
					const double dot_error = Gamma(WIDTH / 32.0 + 40.0) * dot_magnitude + 8.0 * UNIT_F32 * fabs(dot);
					const double left_error = Gamma(WIDTH / 32.0 + 40.0) * left, right_error = Gamma(WIDTH / 32.0 + 40.0) * right;
					int corner;
					for ( corner = 0; corner < 8; corner++ )
						gate_error = fmax(gate_error,fabs(SignedSqrtGate(dot + ((corner & 1) != 0 ? dot_error : -dot_error),left + ((corner & 2) != 0 ? left_error : -left_error),
							right + ((corner & 4) != 0 ? right_error : -right_error),WIDTH,epsilon) - gate));
					gate_error += 16.0 * FUNCTION_ERROR;
				}
				for ( d = 0u; d < WIDTH; d++ )
				{
					const double y = Bf16(h[d]) + gate * Bf16(v[d]);
					const double slack = gate_error * fabs(Bf16(v[d])) + 2.0 * UNIT_F32 * fabs(y);
					Observe(check,Bf16(sv[((uint64_t)row * STREAMS + stream) * WIDTH + d]),RoundBf16(y),fmax(FlipSlack(y,slack / fmax(fabs(y),1e-30)),
						fabs(RoundBf16(y + slack) - RoundBf16(y))));
				}
			}
	}
	snprintf(shape,sizeof(shape),"rows %u, 4 streams x 5120, value gate",rows);
	Report("stream_key_gate",shape,&clean,&corrupted,"bf16 flip slack of h + g v within |v| dg; dg from gamma sums on the dot and norms, 16 eps32 of the sigmoid");
	free(before);
	SparkDeviceFree(&streams);
	SparkDeviceFree(&kv);
	SparkDeviceFree(&query);
	SparkDeviceFree(&key);
}

static void TestKvCompress(uint32_t ratio)
{
	enum { ROWS = 8u, SEQUENCES = 2u, WIDTH = 512u, SLOTS = 3u };
	static const uint32_t positions_init[ROWS] = { 5u, 6u, 7u, 8u, 9u, 0u, 1u, 2u };
	SparkDeviceBuffer kv, score, state, positions, begin, slots, pooled;
	float *kvv = (float *)Shared(&kv,ROWS * WIDTH * 4u,"compress kv");
	float *sc = (float *)Shared(&score,ROWS * WIDTH * 4u,"compress score");
	float *st = (float *)Shared(&state,SLOTS * 2u * WIDTH * 4u,"compress state");
	uint32_t *pv = (uint32_t *)Shared(&positions,ROWS * 4u,"compress positions");
	uint32_t *bv = (uint32_t *)Shared(&begin,(SEQUENCES + 1u) * 4u,"compress row begin");
	uint32_t *slot = (uint32_t *)Shared(&slots,SEQUENCES * 4u,"compress slots");
	uint16_t *ov = (uint16_t *)Shared(&pooled,ROWS * WIDTH * 2u,"compress pooled");
	float *carried = (float *)malloc(SLOTS * 2u * WIDTH * 4u);
	SparkOpsSequences sequences;
	SparkCompressParams params;
	Check clean, corrupted;
	char shape[64];
	uint32_t pass, row, c, i;
	memcpy(pv,positions_init,sizeof(positions_init));
	bv[0] = 0u;
	bv[1] = 5u;
	bv[2] = ROWS;
	slot[0] = 2u;
	slot[1] = 0u;
	for ( i = 0u; i < ROWS * WIDTH; i++ )
	{
		kvv[i] = (float)Normal();
		sc[i] = (float)(3.0 * Normal());
	}
	for ( i = 0u; i < SLOTS * 2u * WIDTH; i++ )
		carried[i] = (float)(2.0 * Normal());
	memset(&params,0,sizeof(params));
	params.rows = ROWS;
	params.sequences = SEQUENCES;
	params.width = WIDTH;
	params.ratio = ratio;
	params.state_stride = 2u * WIDTH;
	params.commit = 1u;
	memset(&sequences,0,sizeof(sequences));
	sequences.state_index = Whole(&slots);
	sequences.row_begin = Whole(&begin);
	sequences.sequences = SEQUENCES;
	sequences.commit = 1u;
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted;
		memset(check,0,sizeof(*check));
		memcpy(st,carried,SLOTS * 2u * WIDTH * 4u);
		memset(ov,0xff,ROWS * WIDTH * 2u);
		if ( pass == 1u )
			st[2u * 2u * WIDTH + 17u] += ratio == 1u ? 0.0f : 8.0f;
		if ( pass == 1u && ratio == 1u )
			kvv[3u * WIDTH + 9u] += 1.0f;
		if ( !Run(SparkOpsKvCompress(&ops,queue,Whole(&kv),Whole(&score),Whole(&state),&sequences,Whole(&positions),Whole(&pooled),&params),"kv_compress") )
			break;
		if ( pass == 1u && ratio == 1u )
			kvv[3u * WIDTH + 9u] -= 1.0f;
		for ( row = 0u; row < ROWS; row++ )
		{
			const uint32_t lane = row < 5u ? 0u : 1u, inside = row != 0u && row != 5u;
			if ( ratio == 2u && (positions_init[row] + 1u) % 2u != 0u )
				continue;
			for ( c = 0u; c < WIDTH; c++ )
			{
				if ( ratio == 1u )
				{
					Observe(check,Bf16(ov[row * WIDTH + c]),RoundBf16(kvv[row * WIDTH + c]),0.0);
					continue;
				}
				const double first = inside ? kvv[(row - 1u) * WIDTH + c] : carried[slot[lane] * 2u * WIDTH + c];
				const double first_score = inside ? sc[(row - 1u) * WIDTH + c] : carried[slot[lane] * 2u * WIDTH + WIDTH + c];
				const double second = kvv[row * WIDTH + c], second_score = sc[row * WIDTH + c], top = fmax(first_score,second_score);
				const double e0 = exp(first_score - top), e1 = exp(second_score - top), y = (first * e0 + second * e1) / (e0 + e1);
				const double slack = 4.0 * FUNCTION_ERROR * (fabs(first) + fabs(second)) + 8.0 * UNIT_F32 * fabs(y);
				Observe(check,Bf16(ov[row * WIDTH + c]),RoundBf16(y),fabs(RoundBf16(y + slack) - RoundBf16(y)) + fabs(RoundBf16(y - slack) - RoundBf16(y)));
			}
		}
		for ( c = 0u; ratio == 2u && c < WIDTH; c++ )
		{
			Observe(check,st[0u * 2u * WIDTH + c],kvv[7u * WIDTH + c],0.0);
			Observe(check,st[0u * 2u * WIDTH + WIDTH + c],sc[7u * WIDTH + c],0.0);
			Observe(check,st[2u * 2u * WIDTH + c],carried[2u * 2u * WIDTH + c],0.0);
			Observe(check,st[1u * 2u * WIDTH + c],carried[1u * 2u * WIDTH + c],0.0);
		}
	}
	snprintf(shape,sizeof(shape),"2 sequences, 8 rows x 512, ratio %u%s",ratio,ratio == 2u ? ", carried pair" : "");
	Report("kv_compress",shape,&clean,&corrupted,ratio == 2u ? "bf16 flip of the softmax-gated pair within 4*16 eps32 (|a| + |b|); the saved state exact" :
		"exact: bf16 of the projection");
	free(carried);
	SparkDeviceFree(&kv);
	SparkDeviceFree(&score);
	SparkDeviceFree(&state);
	SparkDeviceFree(&positions);
	SparkDeviceFree(&begin);
	SparkDeviceFree(&slots);
	SparkDeviceFree(&pooled);
}

static void TestCompressedPositions(uint32_t ratio)
{
	enum { ROWS = 9u };
	static const uint32_t positions_init[ROWS] = { 0u, 1u, 2u, 3u, 510u, 511u, 512u, 1023u, 77u };
	SparkDeviceBuffer positions, store, rope, last;
	uint32_t *pv = (uint32_t *)Shared(&positions,ROWS * 4u,"compressed positions");
	uint32_t *sv = (uint32_t *)Shared(&store,ROWS * 4u,"compressed store");
	uint32_t *rv = (uint32_t *)Shared(&rope,ROWS * 4u,"compressed rope");
	uint32_t *lv = (uint32_t *)Shared(&last,ROWS * 4u,"compressed last");
	SparkCompressParams params;
	Check clean, corrupted;
	char shape[48];
	uint32_t pass, row;
	memset(&params,0,sizeof(params));
	params.rows = ROWS;
	params.ratio = ratio;
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted;
		memset(check,0,sizeof(*check));
		memcpy(pv,positions_init,sizeof(positions_init));
		if ( pass == 1u )
			pv[2] += 1u;
		if ( !Run(SparkOpsCompressedPositions(&ops,queue,Whole(&positions),Whole(&store),Whole(&rope),Whole(&last),&params),"compressed_positions") )
			break;
		for ( row = 0u; row < ROWS; row++ )
		{
			const uint32_t p = positions_init[row];
			Observe(check,sv[row],(p + 1u) % ratio == 0u ? (double)(p / ratio) : (double)SPARK_KV_SKIP,0.0);
			Observe(check,rv[row],(double)(uint32_t)(p + 1u - ratio),0.0);
			Observe(check,lv[row],(double)(uint32_t)((p + 1u) / ratio - 1u),0.0);
		}
	}
	snprintf(shape,sizeof(shape),"9 rows, ratio %u",ratio);
	Report("compressed_positions",shape,&clean,&corrupted,"exact: the store index or the skip mark, the group's first position, the last visible key");
	SparkDeviceFree(&positions);
	SparkDeviceFree(&store);
	SparkDeviceFree(&rope);
	SparkDeviceFree(&last);
}

static void TestAttentionExtra(uint32_t heads)
{
	enum { DIM = 512u, CONTEXT = 600u, WINDOW = 128u, SEQUENCES = 2u, ROWS = 7u };
	static const uint32_t positions_init[ROWS] = { 596u, 597u, 598u, 599u, 0u, 1u, 300u };
	const uint32_t pages = (CONTEXT + ATT_SLOTS - 1u) / ATT_SLOTS, pool_pages = SEQUENCES * pages;
	const uint64_t layer = (uint64_t)pool_pages * ATT_SLOTS * 2u * DIM;
	const float scale = 0.04419417382415922f;
	SparkDeviceBuffer pool, table, store_sequence, store_positions, keys, sinks, query, sequence, positions, extra_positions, partial, output;
	uint16_t *kv = (uint16_t *)Shared(&keys,(uint64_t)SEQUENCES * CONTEXT * DIM * 2u * 2u,"extra attention keys");
	uint32_t *tv = (uint32_t *)Shared(&table,pool_pages * 4u,"extra attention table");
	uint32_t *ssv = (uint32_t *)Shared(&store_sequence,SEQUENCES * CONTEXT * 4u,"extra attention store sequence");
	uint32_t *spv = (uint32_t *)Shared(&store_positions,SEQUENCES * CONTEXT * 4u,"extra attention store positions");
	float *sink = (float *)Shared(&sinks,heads * 4u,"extra attention sinks");
	uint16_t *qv = (uint16_t *)Shared(&query,(uint64_t)ROWS * heads * DIM * 2u,"extra attention query");
	uint32_t *sqv = (uint32_t *)Shared(&sequence,ROWS * 4u,"extra attention sequence");
	uint32_t *pv = (uint32_t *)Shared(&positions,ROWS * 4u,"extra attention positions");
	uint32_t *xv = (uint32_t *)Shared(&extra_positions,ROWS * 4u,"extra attention extra positions");
	uint16_t *ov = (uint16_t *)Shared(&output,(uint64_t)ROWS * heads * DIM * 2u,"extra attention output");
	SparkOpsPaged paged, extra;
	SparkAttentionParams params;
	SparkKvParams store;
	Check clean, corrupted;
	char shape[96];
	uint32_t pass, row, head, d, s, p, part;
	Shared(&pool,2u * layer * 2u,"extra attention pool");
	const SparkTensor sink_tensor = Whole(&sinks);
	Shared(&partial,(uint64_t)ROWS * heads * ((CONTEXT + 127u) / 128u + (CONTEXT / 2u + 127u) / 128u) * (DIM + 2u) * 4u,"extra attention partial");
	FillBf16(kv,(uint64_t)SEQUENCES * CONTEXT * DIM * 2u,1.0);
	FillBf16(qv,(uint64_t)ROWS * heads * DIM,1.0);
	for ( head = 0u; head < heads; head++ )
		sink[head] = (float)(2.0 * Normal());
	for ( p = 0u; p < pool_pages; p++ )
		tv[p] = pool_pages - 1u - p;
	for ( row = 0u; row < ROWS; row++ )
	{
		sqv[row] = row < 4u ? 0u : 1u;
		pv[row] = positions_init[row];
		xv[row] = (positions_init[row] + 1u) / 2u - 1u;
	}
	memset(&paged,0,sizeof(paged));
	memset(&extra,0,sizeof(extra));
	paged.pool = SparkTensorSlice(Whole(&pool),0u,layer * 2u);
	paged.page_table = Whole(&table);
	paged.sequence_of_row = Whole(&store_sequence);
	paged.positions = Whole(&store_positions);
	paged.page_slots = ATT_SLOTS;
	paged.pages_per_sequence = pages;
	paged.pool_pages = pool_pages;
	paged.kv_heads = 1u;
	extra = paged;
	extra.pool = SparkTensorSlice(Whole(&pool),layer * 2u,layer * 2u);
	memset(&store,0,sizeof(store));
	store.kv_heads = 1u;
	store.head_dimension = DIM;
	store.page_slots = ATT_SLOTS;
	store.pages_per_sequence = pages;
	store.key_stride = store.value_stride = DIM;
	store.pool_pages = pool_pages;
	for ( s = 0u; s < SEQUENCES; s++ )
		for ( p = 0u; p < CONTEXT; p++ )
		{
			ssv[s * CONTEXT + p] = s;
			spv[s * CONTEXT + p] = p;
		}
	store.rows = SEQUENCES * CONTEXT;
	Run(SparkOpsKvStore(&ops,queue,&paged,SparkTensorSlice(Whole(&keys),0u,(uint64_t)SEQUENCES * CONTEXT * DIM * 2u),
		SparkTensorSlice(Whole(&keys),0u,(uint64_t)SEQUENCES * CONTEXT * DIM * 2u),&store),"kv_store window");
	for ( s = 0u; s < SEQUENCES; s++ )
		for ( p = 0u; p < CONTEXT; p++ )
			spv[s * CONTEXT + p] = p % 2u == 0u ? p / 2u : SPARK_KV_SKIP;
	store.skip = 1u;
	Run(SparkOpsKvStore(&ops,queue,&extra,SparkTensorSlice(Whole(&keys),(uint64_t)SEQUENCES * CONTEXT * DIM * 2u,(uint64_t)SEQUENCES * CONTEXT * DIM * 2u),
		SparkTensorSlice(Whole(&keys),(uint64_t)SEQUENCES * CONTEXT * DIM * 2u,(uint64_t)SEQUENCES * CONTEXT * DIM * 2u),&store),"kv_store_skip compressed");
	paged.sequence_of_row = extra.sequence_of_row = Whole(&sequence);
	paged.positions = Whole(&positions);
	extra.positions = Whole(&extra_positions);
	memset(&params,0,sizeof(params));
	params.rows = ROWS;
	params.heads = heads;
	params.kv_heads = 1u;
	params.head_dimension = DIM;
	params.page_slots = ATT_SLOTS;
	params.pages_per_sequence = pages;
	params.pool_pages = pool_pages;
	params.query_stride = params.output_stride = heads * DIM;
	params.scale = scale;
	params.has_sinks = 1u;
	params.window = WINDOW;
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted;
		const uint32_t poke_index = 120u;
		uint16_t *compressed = kv + (uint64_t)SEQUENCES * CONTEXT * DIM + ((uint64_t)0u * CONTEXT + 2u * poke_index) * DIM;
		memset(check,0,sizeof(*check));
		if ( pass == 1u )
		{
			SparkDeviceBuffer one_sequence, one_position;
			SparkOpsPaged single = extra;
			uint32_t *poke_sequences = (uint32_t *)Shared(&one_sequence,2u * 4u,"poke sequence");
			uint32_t *poke_positions = (uint32_t *)Shared(&one_position,2u * 4u,"poke position");
			memcpy(compressed + DIM,compressed,DIM * 2u);
			compressed[DIM + 5u] = ToBf16(Bf16(compressed[5]) + 64.0f);
			poke_sequences[0] = poke_sequences[1] = 0u;
			poke_positions[0] = SPARK_KV_SKIP;
			poke_positions[1] = poke_index;
			single.sequence_of_row = Whole(&one_sequence);
			single.positions = Whole(&one_position);
			store.rows = 2u;
			Run(SparkOpsKvStore(&ops,queue,&single,SparkTensorSlice(Whole(&keys),(uint64_t)(compressed - kv) * 2u,2u * DIM * 2u),
				SparkTensorSlice(Whole(&keys),(uint64_t)(compressed - kv) * 2u,2u * DIM * 2u),&store),"kv_store_skip poke");
			SparkDeviceFree(&one_sequence);
			SparkDeviceFree(&one_position);
		}
		if ( !Run(SparkOpsAttentionExtra(&ops,queue,&paged,&extra,Whole(&query),&sink_tensor,Whole(&partial),Whole(&output),&params,pv,xv),"attention_extra") )
			break;
		for ( row = 0u; row < ROWS; row++ )
			for ( head = 0u; head < heads; head++ )
			{
				const uint32_t position = positions_init[row], low = position + 1u > WINDOW ? position + 1u - WINDOW : 0u, visible = (position + 1u) / 2u;
				const uint32_t count = position + 1u - low + visible;
				const uint16_t *q = qv + ((uint64_t)row * heads + head) * DIM;
				double *score = (double *)malloc(count * sizeof(double)), *slack = (double *)malloc(count * sizeof(double)), best = sink[head], total = 0.0;
				double *rounded = (double *)malloc(count * sizeof(double)), *flip = (double *)malloc(count * sizeof(double));
				const uint32_t primary = position + 1u - low;
				const uint16_t **key = (const uint16_t **)malloc(count * sizeof(*key));
				for ( part = 0u; part < count; part++ )
				{
					double dot = 0.0, magnitude = 0.0;
					key[part] = part < position + 1u - low ? kv + ((uint64_t)sqv[row] * CONTEXT + low + part) * DIM :
						kv + (uint64_t)SEQUENCES * CONTEXT * DIM + ((uint64_t)sqv[row] * CONTEXT + 2u * (part - (position + 1u - low))) * DIM;
					for ( d = 0u; d < DIM; d++ )
					{
						dot += (double)Bf16(q[d]) * Bf16(key[part][d]);
						magnitude += fabs((double)Bf16(q[d]) * Bf16(key[part][d]));
					}
					score[part] = dot * scale;
					slack[part] = Gamma(DIM + 2.0) * magnitude * scale + 2.0 * FUNCTION_ERROR * (1.0 + fabs(score[part]));
					best = fmax(best,score[part]);
				}
				for ( part = 0u; part < primary; part++ )
					rounded[part] = AttentionValueWeight(score,slack,low,low,low + part,position + 1u,0u,best,&flip[part]);
				for ( part = primary; part < count; part++ )
					rounded[part] = AttentionValueWeight(score + primary,slack + primary,0u,0u,part - primary,visible,0u,best,&flip[part]);
				for ( part = 0u; part < count; part++ )
					total += (score[part] = exp(score[part] - best));
				total += exp(sink[head] - best);
				for ( d = 0u; d < DIM; d++ )
				{
					double value = 0.0, spread = 0.0, flips = 0.0, magnitude = 0.0;
					for ( part = 0u; part < count; part++ )
					{
						const double v = Bf16(key[part][d]);
						value += rounded[part] / total * v;
						magnitude += score[part] / total * fabs(v);
						spread += score[part] / total * fabs(v) * 2.0 * slack[part];
						flips += flip[part] / total * fabs(v);
					}
					Observe(check,Bf16(ov[((uint64_t)row * heads + head) * DIM + d]),RoundBf16(value),AttentionSlack(value,spread,flips,magnitude,count) +
						4.0 * FUNCTION_ERROR * fabs(value));
				}
				free(score);
				free(slack);
				free(rounded);
				free(flip);
				free(key);
			}
	}
	snprintf(shape,sizeof(shape),"7 rows, %u heads x 512, window 128 plus compressed keys, sinks",heads);
	Report("attention_extra",shape,&clean,&corrupted,"the attention bound over the window and the compressed keys; the control rewrites one compressed key through the skipping store");
	SparkDeviceFree(&pool);
	SparkDeviceFree(&table);
	SparkDeviceFree(&store_sequence);
	SparkDeviceFree(&store_positions);
	SparkDeviceFree(&keys);
	SparkDeviceFree(&sinks);
	SparkDeviceFree(&query);
	SparkDeviceFree(&sequence);
	SparkDeviceFree(&positions);
	SparkDeviceFree(&extra_positions);
	SparkDeviceFree(&partial);
	SparkDeviceFree(&output);
}

static void TestPolyNorm(uint32_t rows, uint32_t width, uint32_t routed, uint32_t sets, double clamp)
{
	const uint32_t stride = 2u * width + 64u, out_stride = width + 32u;
	const double epsilon = 1e-6, bias_clamp = 0.5, scale = 0.5;
	SparkDeviceBuffer input, weights, index, output;
	uint16_t *iv = (uint16_t *)Shared(&input,(uint64_t)rows * stride * 2u,"poly input");
	float *wv = (float *)Shared(&weights,(uint64_t)sets * 4u * sizeof(float),"poly params");
	uint32_t *xv = (uint32_t *)Shared(&index,(uint64_t)rows * sizeof(uint32_t),"poly index");
	uint16_t *ov = (uint16_t *)Shared(&output,(uint64_t)rows * out_stride * 2u,"poly output");
	SparkTensor index_tensor = Whole(&index);
	SparkPolyNormParams params;
	Check clean, corrupted;
	char shape[112];
	uint32_t pass, row, i, set;
	FillBf16(iv,(uint64_t)rows * stride,1.0);
	for ( i = 0u; clamp < 1e5 && i < rows; i++ )
		iv[(uint64_t)i * stride + 7u] = ToBf16((float)(clamp * 1.5));
	for ( set = 0u; set < sets; set++ )
	{
		for ( i = 0u; i < 3u; i++ )
			wv[set * 4u + i] = (float)Normal();
		wv[set * 4u + 3u] = (float)(1.2 * Normal());
	}
	for ( row = 0u; row < rows; row++ )
		xv[row] = sets > 1u ? (uint32_t)(NextRandom() % (sets + 1u)) : 0u;
	if ( sets > 1u )
	{
		xv[0] = sets;
		xv[rows - 1u] = 1u;
	}
	memset(&params,0,sizeof(params));
	params.rows = rows;
	params.width = width;
	params.input_stride = stride;
	params.output_stride = out_stride;
	params.param_count = sets > 1u ? sets : 1u;
	params.indexed = sets > 1u;
	params.routed = routed;
	params.clamp = (float)clamp;
	params.bias_clamp = (float)bias_clamp;
	params.output_scale = (float)scale;
	params.epsilon = (float)epsilon;
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted;
		const uint64_t poke = (uint64_t)(rows - 1u) * stride + 11u;
		const uint16_t saved = iv[poke];
		memset(check,0,sizeof(*check));
		if ( pass == 1u )
			iv[poke] = ToBf16(Bf16(saved) * 64.0f + 3.0f);
		if ( !Run(SparkOpsPolyNormMul(&ops,queue,Whole(&input),Whole(&weights),sets > 1u ? &index_tensor : 0,Whole(&output),&params),"poly_norm_mul") )
			break;
		iv[poke] = saved;
		for ( row = 0u; row < rows; row++ )
		{
			const uint16_t *gate = iv + (uint64_t)row * stride, *up = gate + width;
			const uint32_t which = sets > 1u ? xv[row] : 0u;
			double sum[3] = { 0.0, 0.0, 0.0 }, d[3], w[3], bias;
			if ( which >= params.param_count )
			{
				for ( i = 0u; i < width; i++ )
					Observe(check,Bf16(ov[(uint64_t)row * out_stride + i]),0.0,0.0);
				continue;
			}
			for ( i = 0u; i < width; i++ )
			{
				const double g = fmin(fmax(Bf16(gate[i]),-clamp),clamp);
				sum[0] += g * g;
				sum[1] += g * g * g * g;
				sum[2] += g * g * g * g * g * g;
			}
			for ( i = 0u; i < 3u; i++ )
			{
				d[i] = sqrt(sum[i] / width + epsilon);
				w[i] = Sigmoid(wv[which * 4u + i]);
			}
			bias = routed != 0u ? fmin(fmax(wv[which * 4u + 3u],-bias_clamp),bias_clamp) : wv[which * 4u + 3u];
			for ( i = 0u; i < width; i++ )
			{
				const double g = fmin(fmax(Bf16(gate[i]),-clamp),clamp), u = fmin(fmax(Bf16(up[i]),-clamp),clamp);
				const double terms = fabs(w[0] * g * g * g / d[2]) + fabs(w[1] * g * g / d[1]) + fabs(w[2] * g / d[0]) + fabs(bias);
				const double value = (w[0] * (g * g * g / d[2]) + w[1] * (g * g / d[1]) + w[2] * (g / d[0]) + bias) * u;
				const double slack = (terms * (Gamma(width) * 2.0 + 16.0 * UNIT_F32 + FUNCTION_ERROR)) * fabs(u);
				const double expected = routed != 0u ? fmin(fmax(value,-clamp),clamp) * scale : Bf16(ToBf16((float)value)) * scale;
				const double tolerance = routed != 0u ? UNIT_BF16 * fabs(expected) + slack * scale : UNIT_BF16 * fabs(value) * scale + slack * scale +
					UNIT_BF16 * fabs(expected);
				Observe(check,Bf16(ov[(uint64_t)row * out_stride + i]),expected,tolerance);
			}
		}
	}
	snprintf(shape,sizeof(shape),"rows %u x %u, %s, %u parameter set%s, clamp %g",rows,width,routed != 0u ? "routed" : "dense",sets,sets == 1u ? "" : "s",clamp);
	Report("poly_norm_mul",shape,&clean,&corrupted,"u|y| + |u| (sum of |terms|) (2 gamma_width + 16 eps32 + exp error); dense adds one bf16 rounding of poly x u");
	SparkDeviceFree(&input);
	SparkDeviceFree(&weights);
	SparkDeviceFree(&index);
	SparkDeviceFree(&output);
}

static double RoundBf16Double(double value)
{
	return(Bf16(ToBf16((float)value)));
}

static void TestDifferentialGate(uint32_t rows)
{
	enum { GROUPS = 2u, SIGNAL = 4u, DIM = 128u, LAMBDA = 64u, OFFSET = 8u };
	const uint32_t width = GROUPS * SIGNAL * DIM, heads_stride = GROUPS * (SIGNAL + 1u) * DIM + 32u, gate_stride = width + 16u;
	SparkDeviceBuffer heads, lambda, gate, output;
	uint16_t *hv = (uint16_t *)Shared(&heads,(uint64_t)rows * heads_stride * 2u,"diff heads");
	uint16_t *lv = (uint16_t *)Shared(&lambda,(uint64_t)rows * LAMBDA * 2u,"diff lambda");
	uint16_t *gv = (uint16_t *)Shared(&gate,(uint64_t)rows * gate_stride * 2u,"diff gate");
	uint16_t *ov = (uint16_t *)Shared(&output,(uint64_t)rows * width * 2u,"diff output");
	SparkDifferentialGateParams params;
	Check clean, corrupted;
	char shape[96];
	uint32_t pass, row, element;
	FillBf16(hv,(uint64_t)rows * heads_stride,1.0);
	FillBf16(lv,(uint64_t)rows * LAMBDA,2.0);
	FillBf16(gv,(uint64_t)rows * gate_stride,2.0);
	memset(&params,0,sizeof(params));
	params.rows = rows;
	params.groups = GROUPS;
	params.signal = SIGNAL;
	params.dimension = DIM;
	params.heads_stride = heads_stride;
	params.lambda_stride = LAMBDA;
	params.lambda_offset = OFFSET;
	params.gate_stride = gate_stride;
	params.output_stride = width;
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted;
		const uint64_t poke = (uint64_t)(rows - 1u) * heads_stride + SIGNAL * DIM + 5u;
		const uint16_t saved = hv[poke];
		memset(check,0,sizeof(*check));
		if ( pass == 1u )
			hv[poke] = ToBf16(Bf16(saved) + (Bf16(saved) >= 0.0f ? -4.0f : 4.0f));
		if ( !Run(SparkOpsDifferentialGate(&ops,queue,Whole(&heads),Whole(&lambda),Whole(&gate),Whole(&output),&params),"differential_gate") )
			break;
		hv[poke] = saved;
		for ( row = 0u; row < rows; row++ )
			for ( element = 0u; element < width; element++ )
			{
				const uint32_t head = element / DIM, d = element % DIM, team = head / SIGNAL, member = head % SIGNAL;
				const uint16_t *base = hv + (uint64_t)row * heads_stride + (uint64_t)team * (SIGNAL + 1u) * DIM;
				const double signal = Bf16(base[member * DIM + d]), noise = Bf16(base[SIGNAL * DIM + d]);
				const double weight = RoundBf16Double(Sigmoid(Bf16(lv[(uint64_t)row * LAMBDA + OFFSET + head])));
				const double opened = RoundBf16Double(Sigmoid(Bf16(gv[(uint64_t)row * gate_stride + element])));
				const double combined = RoundBf16Double(signal - RoundBf16Double(weight * noise));
				const double expected = combined * opened;
				Observe(check,Bf16(ov[(uint64_t)row * width + element]),expected,UNIT_BF16 * fabs(expected) + 2.0 * UNIT_BF16 * (fabs(noise) * opened + fabs(combined)));
			}
	}
	snprintf(shape,sizeof(shape),"rows %u, %u groups of %u signal + 1 noise heads x %u",rows,GROUPS,SIGNAL,DIM);
	Report("differential_gate",shape,&clean,&corrupted,"u|y| + 2u(|noise| g + |sig - lambda noise|) for the bf16-rounded sigmoids");
	SparkDeviceFree(&heads);
	SparkDeviceFree(&lambda);
	SparkDeviceFree(&gate);
	SparkDeviceFree(&output);
}

static void TestHcClamped(uint32_t rows)
{
	enum { STREAMS = 4u, WIDTH = 4096u, THREADS = 256u, MIXES = 24u, ITERATIONS = 20u };
	const uint32_t flat = STREAMS * WIDTH, terms = flat / THREADS + 5u + THREADS / 32u;
	const double norm_epsilon = 1e-6, gate_clamp = 10.0, residual_clamp = 20.0, floor_sum = 1e-8;
	SparkDeviceBuffer streams, fn, base, scale, post, comb, mixed;
	uint16_t *sv = (uint16_t *)Shared(&streams,(uint64_t)rows * flat * 2u,"hc clamped streams");
	float *fv = (float *)Shared(&fn,(uint64_t)MIXES * flat * sizeof(float),"hc clamped fn");
	float *bv = (float *)Shared(&base,MIXES * sizeof(float),"hc clamped base");
	float *cv = (float *)Shared(&scale,3u * sizeof(float),"hc clamped scale");
	float *pv = (float *)Shared(&post,(uint64_t)rows * STREAMS * sizeof(float),"hc clamped post");
	float *kv = (float *)Shared(&comb,(uint64_t)rows * STREAMS * STREAMS * sizeof(float),"hc clamped comb");
	uint16_t *mv = (uint16_t *)Shared(&mixed,(uint64_t)rows * WIDTH * 2u,"hc clamped mixed");
	SparkHcParams params;
	Check clean, corrupted, weight_clean, weight_corrupted;
	char shape[96];
	uint64_t index;
	uint32_t pass, row, s, t, d, m, c, iteration, poked_row = 0u, poked_stream = 0u;
	double most_open = -INFINITY;
	FillBf16(sv,(uint64_t)rows * flat,1.0);
	for ( index = 0u; index < (uint64_t)MIXES * flat; index++ )
		fv[index] = (float)(0.05 * Normal());
	for ( m = 0u; m < MIXES; m++ )
		bv[m] = (float)(4.0 * Normal());
	cv[0] = 3.0f;
	cv[1] = 2.5f;
	cv[2] = 6.0f;
	memset(&params,0,sizeof(params));
	params.rows = rows;
	params.streams = STREAMS;
	params.width = WIDTH;
	params.mixes = MIXES;
	params.norm_epsilon = (float)norm_epsilon;
	params.post_magnitude = 1.0f;
	params.iterations = ITERATIONS;
	params.gate_clamp = (float)gate_clamp;
	params.residual_clamp = (float)residual_clamp;
	params.sum_floor = (float)floor_sum;
	for ( row = 0u; row < rows; row++ )
	{
		double dots[STREAMS] = { 0.0 }, square = 0.0;
		for ( index = 0u; index < flat; index++ )
		{
			const double x = Bf16(sv[(uint64_t)row * flat + index]);
			for ( s = 0u; s < STREAMS; s++ )
				dots[s] += x * fv[(uint64_t)s * flat + index];
			square += x * x;
		}
		for ( s = 0u; s < STREAMS; s++ )
		{
			const double pre = dots[s] / sqrt(square / flat + norm_epsilon) * cv[0] + bv[s];
			if ( pre > most_open )
			{
				most_open = pre;
				poked_row = row;
				poked_stream = s;
			}
		}
	}
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted, *weight_check = pass == 0u ? &weight_clean : &weight_corrupted;
		const uint64_t poke = (uint64_t)poked_row * flat + (uint64_t)poked_stream * WIDTH + 333u;
		const uint16_t saved = sv[poke];
		memset(check,0,sizeof(*check));
		memset(weight_check,0,sizeof(*weight_check));
		if ( pass == 1u )
			sv[poke] = ToBf16(Bf16(saved) + (Bf16(saved) >= 0.0f ? -8.0f : 8.0f));
		if ( !Run(SparkOpsHcSiteClamped(&ops,queue,Whole(&streams),Whole(&fn),Whole(&base),Whole(&scale),Whole(&post),Whole(&comb),Whole(&mixed),&params),
			"hc_site_clamped") )
			break;
		sv[poke] = saved;
		for ( row = 0u; row < rows; row++ )
		{
			double dot[MIXES], magnitude[MIXES], square = 0.0, mix[MIXES], error[MIXES], weight[STREAMS], cell[16], sums[STREAMS], inverse, worst = 0.0;
			for ( m = 0u; m < MIXES; m++ )
				dot[m] = magnitude[m] = 0.0;
			for ( index = 0u; index < flat; index++ )
			{
				const double x = Bf16(sv[(uint64_t)row * flat + index]);
				for ( m = 0u; m < MIXES; m++ )
				{
					dot[m] += x * fv[(uint64_t)m * flat + index];
					magnitude[m] += fabs(x * fv[(uint64_t)m * flat + index]);
				}
				square += x * x;
			}
			inverse = 1.0 / sqrt(square / flat + norm_epsilon);
			for ( m = 0u; m < MIXES; m++ )
			{
				mix[m] = dot[m] * inverse;
				error[m] = Gamma(terms) * magnitude[m] * inverse + 4.0 * UNIT_F32 * fabs(mix[m]);
			}
			for ( s = 0u; s < STREAMS; s++ )
			{
				const double pre = mix[s] * cv[0] + bv[s], post_argument = mix[STREAMS + s] * cv[1] + bv[STREAMS + s];
				const double expected = Sigmoid(fmin(fmax(post_argument,-gate_clamp),gate_clamp));
				weight[s] = Sigmoid(fmin(fmax(pre,-gate_clamp),gate_clamp));
				Observe(weight_check,pv[(uint64_t)row * STREAMS + s],expected,0.25 * (error[STREAMS + s] * cv[1] + 8.0 * UNIT_F32 * fabs(post_argument)) +
					4.0 * FUNCTION_ERROR * expected);
			}
			for ( c = 0u; c < 16u; c++ )
			{
				const double argument = mix[2u * STREAMS + c] * cv[2] + bv[2u * STREAMS + c];
				cell[c] = exp(fmin(fmax(argument,-residual_clamp),residual_clamp));
				worst = fmax(worst,error[2u * STREAMS + c] * cv[2] + 8.0 * UNIT_F32 * fabs(argument));
			}
			for ( iteration = 0u; iteration < ITERATIONS; iteration++ )
			{
				for ( s = 0u; s < STREAMS; s++ )
				{
					sums[s] = 0.0;
					for ( t = 0u; t < STREAMS; t++ )
						sums[s] += cell[s * STREAMS + t];
					for ( t = 0u; t < STREAMS; t++ )
						cell[s * STREAMS + t] /= fmax(sums[s],floor_sum);
				}
				for ( t = 0u; t < STREAMS; t++ )
				{
					sums[t] = 0.0;
					for ( s = 0u; s < STREAMS; s++ )
						sums[t] += cell[s * STREAMS + t];
				}
				for ( c = 0u; c < 16u; c++ )
					cell[c] /= fmax(sums[c % STREAMS],floor_sum);
			}
			for ( s = 0u; s < STREAMS; s++ )
				for ( t = 0u; t < STREAMS; t++ )
					Observe(weight_check,kv[(uint64_t)row * 16u + t * STREAMS + s],cell[s * STREAMS + t],
						fabs(cell[s * STREAMS + t]) * (8.0 * worst + 2.0 * ITERATIONS * 8.0 * UNIT_F32 + 2.0 * FUNCTION_ERROR) + 1e-9);
			for ( d = 0u; d < WIDTH; d++ )
			{
				double y = 0.0, slack = 0.0;
				for ( s = 0u; s < STREAMS; s++ )
				{
					const double x = Bf16(sv[(uint64_t)row * flat + s * WIDTH + d]);
					const double weight_error = 0.25 * (error[s] * cv[0] + 8.0 * UNIT_F32 * fabs(mix[s] * cv[0] + bv[s])) + 4.0 * FUNCTION_ERROR * weight[s];
					y += weight[s] * x;
					slack += fabs(x) * weight_error + Gamma(STREAMS) * fabs(weight[s] * x);
				}
				Observe(check,Bf16(mv[(uint64_t)row * WIDTH + d]),y,UNIT_BF16 * fabs(y) + slack);
			}
		}
	}
	snprintf(shape,sizeof(shape),"rows %u, 4 streams x 4096, clamps 10 / 20, 20 floored passes",rows);
	Report("hc_site_clamped",shape,&clean,&corrupted,"u|y| + sum_s |x_s| dw_s, dw from gamma_(flat/256 + 5 + 8) on the mix dots");
	Report("hc_site_clamped post comb",shape,&weight_clean,&weight_corrupted,"the mix-dot bound through the clamped sigmoid and exp, 20 floored passes x 8 eps32; comb stored target-major");
	SparkDeviceFree(&streams);
	SparkDeviceFree(&fn);
	SparkDeviceFree(&base);
	SparkDeviceFree(&scale);
	SparkDeviceFree(&post);
	SparkDeviceFree(&comb);
	SparkDeviceFree(&mixed);
}

static uint32_t IndexerTopkKey(float value)
{
	uint32_t bits;
	memcpy(&bits,&value,4);
	return(bits ^ ((bits >> 31u) != 0u ? 0xffffffffu : 0x80000000u));
}

static int IndexerKeyDescending(const void *left, const void *right)
{
	const uint32_t a = *(const uint32_t *)left, b = *(const uint32_t *)right;
	return(a < b ? 1 : a > b ? -1 : 0);
}

static void IndexerExpectTopk(const float *scores, uint32_t n, uint32_t k, uint32_t *expected)
{
	uint32_t *keys, i, threshold, greater = 0u, taken = 0u, out = 0u;
	if ( n <= k )
	{
		for ( i = 0u; i < k; i++ )
			expected[i] = i < n ? i : SPARK_INDEXER_NONE;
		return;
	}
	keys = (uint32_t *)malloc((uint64_t)n * sizeof(uint32_t));
	for ( i = 0u; i < n; i++ )
		keys[i] = IndexerTopkKey(scores[i]);
	qsort(keys,n,sizeof(uint32_t),IndexerKeyDescending);
	threshold = keys[k - 1u];
	for ( i = 0u; i < n; i++ )
		if ( IndexerTopkKey(scores[i]) > threshold )
			greater++;
	for ( i = 0u; i < n; i++ )
	{
		const uint32_t key = IndexerTopkKey(scores[i]);
		if ( key > threshold || (key == threshold && taken < k - greater) )
		{
			taken += key == threshold ? 1u : 0u;
			expected[out++] = i;
		}
	}
	free(keys);
}

static void TestIndexerTopk(uint32_t topk)
{
	enum { ROWS = 5u, VISIBLE = 1000u };
	static const float specials[6] = { 0.0f, -0.0f, 1.0e-40f, -1.0e-40f, 3.0f, -3.0f };
	const uint32_t stride = SparkIndexerScoreStride(4000u), small = SparkIndexerScoreStride(200u);
	SparkDeviceBuffer scores, selected;
	float *sv = (float *)Shared(&scores,(uint64_t)ROWS * stride * 4u,"indexer topk scores");
	uint32_t *ov = (uint32_t *)Shared(&selected,(uint64_t)ROWS * topk * 4u,"indexer topk selected");
	uint32_t *expected = (uint32_t *)malloc((uint64_t)ROWS * topk * sizeof(uint32_t));
	Check clean, corrupted;
	char shape[96];
	uint32_t pass, row, i;
	for ( row = 0u; row < ROWS; row++ )
		for ( i = 0u; i < stride; i++ )
		{
			const uint32_t pick = (uint32_t)(NextRandom() % 8u);
			sv[(uint64_t)row * stride + i] = row == 0u ? (float)Normal() : row == 1u ? (float)(floor(2.0 * Normal()) / 2.0) :
				row == 2u ? (i < VISIBLE ? (float)Normal() : -INFINITY) : row == 3u ? (pick < 6u ? specials[pick] : (float)Normal()) : 1.0f;
		}
	for ( row = 0u; row < ROWS; row++ )
		IndexerExpectTopk(sv + (uint64_t)row * stride,stride,topk,expected + (uint64_t)row * topk);
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted;
		memset(check,0,sizeof(*check));
		if ( pass == 1u )
			sv[expected[0]] = -1.0e30f;
		if ( !Run(SparkIndexerTopk(&ops,queue,Whole(&scores),Whole(&selected),ROWS,stride,topk),"indexer_topk") )
			break;
		for ( i = 0u; i < ROWS * topk; i++ )
			Observe(check,(double)ov[i],(double)expected[i],0.0);
	}
	if ( Run(SparkIndexerTopk(&ops,queue,Whole(&scores),Whole(&selected),1u,small,topk),"indexer_topk short row") )
		for ( i = 0u; i < topk; i++ )
			Observe(&clean,(double)ov[i],i < small ? (double)i : (double)SPARK_INDEXER_NONE,0.0);
	snprintf(shape,sizeof(shape),"5 rows x %u scores, top %u, ties, -inf, signed zeros, short row",stride,topk);
	Report("indexer_topk",shape,&clean,&corrupted,"exact: the k largest radix keys, ties to the lower index, ascending; the control lowers one chosen score");
	free(expected);
	SparkDeviceFree(&scores);
	SparkDeviceFree(&selected);
}

static void TestIndexerExpand(void)
{
	enum { ROWS = 4u, TOPK = 8u, RATIO = 4u };
	static const uint32_t positions_init[ROWS] = { 40u, 43u, 2u, 200u };
	static const uint32_t pools_init[ROWS][TOPK] = {
		{ 0u, 3u, 5u, 9u, 10u, SPARK_INDEXER_NONE, SPARK_INDEXER_NONE, SPARK_INDEXER_NONE },
		{ 1u, 2u, 4u, 6u, 8u, 10u, SPARK_INDEXER_NONE, SPARK_INDEXER_NONE },
		{ 0u, SPARK_INDEXER_NONE, SPARK_INDEXER_NONE, SPARK_INDEXER_NONE, SPARK_INDEXER_NONE, SPARK_INDEXER_NONE, SPARK_INDEXER_NONE, SPARK_INDEXER_NONE },
		{ 7u, 13u, 22u, 31u, 40u, 44u, 48u, 49u } };
	SparkIndexerShape shape;
	SparkDeviceBuffer pools, positions, selected;
	Check clean, corrupted;
	uint32_t *pv, *rv, *ov, *expected, width, pass, row, i, j;
	memset(&shape,0,sizeof(shape));
	shape.topk = TOPK;
	shape.key_ratio = RATIO;
	width = SparkIndexerExpandWidth(&shape);
	pv = (uint32_t *)Shared(&pools,ROWS * TOPK * 4u,"indexer expand pools");
	rv = (uint32_t *)Shared(&positions,ROWS * 4u,"indexer expand positions");
	ov = (uint32_t *)Shared(&selected,(uint64_t)ROWS * width * 4u,"indexer expand selected");
	expected = (uint32_t *)malloc((uint64_t)ROWS * width * sizeof(uint32_t));
	for ( row = 0u; row < ROWS; row++ )
	{
		const uint32_t context = positions_init[row] + 1u, closed = context / RATIO * RATIO;
		rv[row] = positions_init[row];
		memcpy(pv + row * TOPK,pools_init[row],TOPK * 4u);
		for ( i = 0u; i < width; i++ )
			expected[row * width + i] = SPARK_INDEXER_NONE;
		for ( i = 0u; i < TOPK; i++ )
			for ( j = 0u; j < RATIO; j++ )
				if ( pools_init[row][i] != SPARK_INDEXER_NONE && pools_init[row][i] * RATIO + j < closed )
					expected[row * width + i * RATIO + j] = pools_init[row][i] * RATIO + j;
		for ( j = 0u; closed + j < context; j++ )
			expected[row * width + TOPK * RATIO + j] = closed + j;
	}
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted;
		memset(check,0,sizeof(*check));
		if ( pass == 1u )
			pv[3u * TOPK + 2u] = 23u;
		if ( !Run(SparkIndexerExpandPools(&ops,queue,Whole(&pools),Whole(&positions),Whole(&selected),&shape,ROWS,width),"indexer_expand_pools") )
			break;
		for ( i = 0u; i < ROWS * width; i++ )
			Observe(check,(double)ov[i],(double)expected[i],0.0);
	}
	Report("indexer_expand_pools","4 rows, top 8 pools of 4, open, NONE and unclosed pools",&clean,&corrupted,
		"exact: each closed chosen pool's positions, then the open pool's, NONE elsewhere; the control moves one chosen pool");
	free(expected);
	SparkDeviceFree(&pools);
	SparkDeviceFree(&positions);
	SparkDeviceFree(&selected);
}

static void TestIndexerScore(uint32_t heads, uint32_t mode)
{
	enum { DIM = 128u, CONTEXT = 600u, SEQUENCES = 2u, ROWS = 4u, SLOTS = 64u };
	static const uint32_t sequence_init[ROWS] = { 0u, 0u, 1u, 1u }, position_init[ROWS] = { 599u, 300u, 63u, 0u };
	static const char *const modes[4] = { "bf16 weights", "f32 weights", "shared f32 weights in head order", "bf16 weights in head order, BF16 terms" };
	const uint32_t pages = (CONTEXT + SLOTS - 1u) / SLOTS, pool_pages = SEQUENCES * pages, stride = SparkIndexerScoreStride(CONTEXT);
	const float scale = 0.08838834764831845f;
	SparkIndexerShape shape;
	SparkIndexerCache cache;
	SparkDeviceBuffer pool, table, query, weights, sequence, positions, scores;
	uint16_t *kp = (uint16_t *)Shared(&pool,(uint64_t)pool_pages * SLOTS * DIM * 2u,"indexer score pool");
	uint32_t *tv = (uint32_t *)Shared(&table,pool_pages * 4u,"indexer score table");
	uint16_t *qv = (uint16_t *)Shared(&query,(uint64_t)ROWS * heads * DIM * 2u,"indexer score query");
	uint16_t *wb = (uint16_t *)Shared(&weights,(uint64_t)ROWS * heads * 4u,"indexer score weights");
	float *wf = (float *)wb;
	uint32_t *sq = (uint32_t *)Shared(&sequence,ROWS * 4u,"indexer score sequence");
	uint32_t *ps = (uint32_t *)Shared(&positions,ROWS * 4u,"indexer score positions");
	float *sv = (float *)Shared(&scores,SparkIndexerScoreBytes(ROWS,stride),"indexer score scores");
	double *weight = (double *)malloc((uint64_t)ROWS * heads * sizeof(double));
	double *expect = (double *)malloc((uint64_t)ROWS * CONTEXT * sizeof(double)), *bound = (double *)malloc((uint64_t)ROWS * CONTEXT * sizeof(double));
	Check clean, corrupted;
	char shape_text[96];
	uint32_t pass, row, h, p, d;
	FillBf16(kp,(uint64_t)pool_pages * SLOTS * DIM,1.0);
	FillBf16(qv,(uint64_t)ROWS * heads * DIM,1.0);
	for ( p = 0u; p < pool_pages; p++ )
		tv[p] = pool_pages - 1u - p;
	for ( row = 0u; row < ROWS; row++ )
	{
		sq[row] = sequence_init[row];
		ps[row] = position_init[row];
		for ( h = 0u; h < heads; h++ )
		{
			const float w = (float)(0.125 * Normal());
			if ( mode == 0u || mode == 3u )
			{
				wb[row * heads + h] = ToBf16(w);
				weight[row * heads + h] = Bf16(wb[row * heads + h]);
			}
			else if ( mode == 1u || row == 0u )
				weight[row * heads + h] = wf[row * heads + h] = w;
			else
				weight[row * heads + h] = wf[h];
		}
	}
	memset(&shape,0,sizeof(shape));
	shape.heads = heads;
	shape.head_dimension = DIM;
	shape.score_scale = mode == 3u ? 1.0f : scale;
	shape.topk = 512u;
	shape.weight_f32 = mode == 1u || mode == 2u ? 1u : 0u;
	shape.weight_shared = mode == 2u ? 1u : 0u;
	shape.heads_in_order = mode >= 2u ? 1u : 0u;
	shape.round_bf16 = mode == 3u ? 1u : 0u;
	memset(&cache,0,sizeof(cache));
	cache.pool = Whole(&pool);
	cache.page_table = Whole(&table);
	cache.page_slots = SLOTS;
	cache.pages_per_sequence = pages;
	cache.pool_pages = pool_pages;
	cache.sequences = SEQUENCES;
	for ( row = 0u; row < ROWS; row++ )
		for ( p = 0u; p <= position_init[row]; p++ )
		{
			const uint16_t *key = kp + (uint64_t)tv[sequence_init[row] * pages + p / SLOTS] * SLOTS * DIM + (uint64_t)(p % SLOTS) * DIM;
			double total = 0.0, magnitude = 0.0;
			for ( h = 0u; h < heads; h++ )
			{
				const uint16_t *q = qv + ((uint64_t)row * heads + h) * DIM;
				double dot = 0.0, size = 0.0;
				for ( d = 0u; d < DIM; d++ )
				{
					dot += (double)Bf16(q[d]) * Bf16(key[d]);
					size += fabs((double)Bf16(q[d]) * Bf16(key[d]));
				}
				total += weight[row * heads + h] * fmax(dot,0.0);
				magnitude += fabs(weight[row * heads + h]) * size;
			}
			expect[row * CONTEXT + p] = mode == 3u ? total : total * scale;
			bound[row * CONTEXT + p] = mode == 3u ? (2.0 * UNIT_BF16 + Gamma(DIM + heads + 2.0)) * magnitude + UNIT_BF16 * fabs(total) :
				Gamma(DIM + heads + 2.0) * magnitude * scale;
		}
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted;
		memset(check,0,sizeof(*check));
		if ( pass == 1u )
		{
			uint16_t *key = kp + (uint64_t)tv[0u * pages + 5u / SLOTS] * SLOTS * DIM + (uint64_t)(5u % SLOTS) * DIM;
			key[7] = ToBf16(Bf16(key[7]) + 16.0f);
		}
		if ( !Run(SparkIndexerScore(&ops,queue,&cache,Whole(&query),Whole(&weights),Whole(&sequence),Whole(&positions),Whole(&scores),&shape,ROWS,stride),"indexer_score") )
			break;
		for ( row = 0u; row < ROWS; row++ )
			for ( p = 0u; p < stride; p++ )
			{
				const float got = sv[(uint64_t)row * stride + p];
				if ( p <= position_init[row] )
				{
					uint32_t bits;
					memcpy(&bits,&got,4);
					Observe(check,got,expect[row * CONTEXT + p],bound[row * CONTEXT + p]);
					if ( mode == 3u )
						Observe(check,(bits & 0xffffu) != 0u ? 1.0 : 0.0,0.0,0.0);
				}
				else
					Observe(check,isinf(got) && got < 0.0f ? 0.0 : 1.0,0.0,0.0);
			}
	}
	snprintf(shape_text,sizeof(shape_text),"4 rows, %u heads x 128, 600 keys, %s",heads,modes[mode]);
	Report("indexer_score",shape_text,&clean,&corrupted,"gamma_(128 + heads + 2) sum_h |w_h| sum_d |q k| x scale; -inf past each row's position; the control moves one key");
	free(weight);
	free(expect);
	free(bound);
	SparkDeviceFree(&pool);
	SparkDeviceFree(&table);
	SparkDeviceFree(&query);
	SparkDeviceFree(&weights);
	SparkDeviceFree(&sequence);
	SparkDeviceFree(&positions);
	SparkDeviceFree(&scores);
}

static void TestIndexerAttention(uint32_t heads, uint32_t kv, uint32_t dim)
{
	enum { CONTEXT = 3000u, SEQUENCES = 2u, ROWS = 4u, CHOSEN = 2000u, LATE = 3u, TOPK = SPARK_INDEXER_MAX_TOPK + 3u };
	static const uint32_t sequence_init[ROWS] = { 0u, 0u, 1u, 1u }, position_init[ROWS] = { 2999u, 2100u, 700u, 1u };
	const uint32_t pages = (CONTEXT + ATT_SLOTS - 1u) / ATT_SLOTS, pool_pages = SEQUENCES * pages;
	const uint32_t compact_pages = (TOPK + ATT_SLOTS - 1u) / ATT_SLOTS, compact_pool_pages = ROWS * compact_pages;
	const uint64_t width = (uint64_t)kv * dim;
	SparkDeviceBuffer pool, table, fill_sequence, fill_positions, keys, values, compact, compact_table, compact_keys, compact_values;
	SparkDeviceBuffer compact_fill_sequence, compact_fill_positions, compact_sequence, compact_positions, query, sinks, sequence, positions;
	SparkDeviceBuffer selected, partial, gathered, dense;
	uint16_t *kk = (uint16_t *)Shared(&keys,(uint64_t)SEQUENCES * CONTEXT * width * 2u,"indexer attention keys");
	uint16_t *kvv = (uint16_t *)Shared(&values,(uint64_t)SEQUENCES * CONTEXT * width * 2u,"indexer attention values");
	uint16_t *ck = (uint16_t *)Shared(&compact_keys,(uint64_t)ROWS * TOPK * width * 2u,"indexer attention compact keys");
	uint16_t *cv = (uint16_t *)Shared(&compact_values,(uint64_t)ROWS * TOPK * width * 2u,"indexer attention compact values");
	uint32_t *tv = (uint32_t *)Shared(&table,pool_pages * 4u,"indexer attention table");
	uint32_t *ctv = (uint32_t *)Shared(&compact_table,compact_pool_pages * 4u,"indexer attention compact table");
	uint32_t *fs = (uint32_t *)Shared(&fill_sequence,SEQUENCES * CONTEXT * 4u,"indexer attention fill sequence");
	uint32_t *fp = (uint32_t *)Shared(&fill_positions,SEQUENCES * CONTEXT * 4u,"indexer attention fill positions");
	uint32_t *cfs = (uint32_t *)Shared(&compact_fill_sequence,ROWS * TOPK * 4u,"indexer attention compact fill sequence");
	uint32_t *cfp = (uint32_t *)Shared(&compact_fill_positions,ROWS * TOPK * 4u,"indexer attention compact fill positions");
	uint32_t *cs = (uint32_t *)Shared(&compact_sequence,ROWS * 4u,"indexer attention compact sequence");
	uint32_t *cp = (uint32_t *)Shared(&compact_positions,ROWS * 4u,"indexer attention compact positions");
	uint32_t *rs = (uint32_t *)Shared(&sequence,ROWS * 4u,"indexer attention sequence");
	uint32_t *rp = (uint32_t *)Shared(&positions,ROWS * 4u,"indexer attention positions");
	uint32_t *sel = (uint32_t *)Shared(&selected,SparkIndexerSelectedBytes(ROWS,TOPK),"indexer attention selected");
	uint16_t *qv = (uint16_t *)Shared(&query,(uint64_t)ROWS * heads * dim * 2u,"indexer attention query");
	float *sink = (float *)Shared(&sinks,heads * 4u,"indexer attention sinks");
	uint16_t *gv = (uint16_t *)Shared(&gathered,(uint64_t)ROWS * heads * dim * 2u,"indexer attention gathered");
	uint16_t *dv = (uint16_t *)Shared(&dense,(uint64_t)ROWS * heads * dim * 2u,"indexer attention dense");
	const SparkTensor sink_tensor = Whole(&sinks);
	SparkOpsPaged paged, packed;
	SparkKvParams store;
	SparkAttentionParams params, dense_params;
	Check clean, corrupted;
	char shape[96];
	uint32_t used[ROWS], pass, row, i, j, filled = 0u;
	Shared(&pool,(uint64_t)pool_pages * ATT_SLOTS * width * 2u * 2u,"indexer attention pool");
	Shared(&compact,(uint64_t)compact_pool_pages * ATT_SLOTS * width * 2u * 2u,"indexer attention compact pool");
	Shared(&partial,SparkIndexerAttentionScratchBytes(ROWS,heads,dim,TOPK),"indexer attention partial");
	FillBf16(kk,(uint64_t)SEQUENCES * CONTEXT * width,1.0);
	FillBf16(kvv,(uint64_t)SEQUENCES * CONTEXT * width,1.0);
	FillBf16(qv,(uint64_t)ROWS * heads * dim,1.0);
	for ( i = 0u; i < heads; i++ )
		sink[i] = (float)(2.0 * Normal());
	for ( i = 0u; i < pool_pages; i++ )
		tv[i] = pool_pages - 1u - i;
	for ( i = 0u; i < compact_pool_pages; i++ )
		ctv[i] = compact_pool_pages - 1u - i;
	for ( i = 0u; i < SEQUENCES * CONTEXT; i++ )
	{
		fs[i] = i / CONTEXT;
		fp[i] = i % CONTEXT;
	}
	for ( row = 0u; row < ROWS; row++ )
	{
		uint32_t *chosen = sel + (uint64_t)row * TOPK, visible = position_init[row] + 1u, need = CHOSEN, count = 0u;
		for ( i = 0u; i < visible; i++ )
			if ( visible <= CHOSEN || NextRandom() % (visible - i) < need )
			{
				chosen[count++] = i;
				need -= need != 0u ? 1u : 0u;
			}
		used[row] = count;
		for ( j = 0u; j < LATE; j++ )
			chosen[count + j] = visible + j;
		for ( j = count + LATE; j < TOPK; j++ )
			chosen[j] = SPARK_INDEXER_NONE;
		for ( j = 0u; j < count; j++ )
		{
			const uint64_t source = (uint64_t)sequence_init[row] * CONTEXT + chosen[j];
			memcpy(ck + (uint64_t)filled * width,kk + source * width,width * 2u);
			memcpy(cv + (uint64_t)filled * width,kvv + source * width,width * 2u);
			cfs[filled] = row;
			cfp[filled] = j;
			filled++;
		}
		rs[row] = sequence_init[row];
		rp[row] = position_init[row];
		cs[row] = row;
		cp[row] = count - 1u;
	}
	memset(&paged,0,sizeof(paged));
	paged.pool = Whole(&pool);
	paged.page_table = Whole(&table);
	paged.sequence_of_row = Whole(&fill_sequence);
	paged.positions = Whole(&fill_positions);
	paged.page_slots = ATT_SLOTS;
	paged.pages_per_sequence = pages;
	paged.pool_pages = pool_pages;
	paged.kv_heads = kv;
	packed = paged;
	packed.pool = Whole(&compact);
	packed.page_table = Whole(&compact_table);
	packed.sequence_of_row = Whole(&compact_fill_sequence);
	packed.positions = Whole(&compact_fill_positions);
	packed.pages_per_sequence = compact_pages;
	packed.pool_pages = compact_pool_pages;
	memset(&store,0,sizeof(store));
	store.rows = SEQUENCES * CONTEXT;
	store.kv_heads = kv;
	store.head_dimension = dim;
	store.page_slots = ATT_SLOTS;
	store.pages_per_sequence = pages;
	store.key_stride = store.value_stride = (uint32_t)width;
	store.pool_pages = pool_pages;
	Run(SparkOpsKvStore(&ops,queue,&paged,Whole(&keys),Whole(&values),&store),"kv_store indexer attention");
	store.rows = filled;
	store.pages_per_sequence = compact_pages;
	store.pool_pages = compact_pool_pages;
	Run(SparkOpsKvStore(&ops,queue,&packed,SparkTensorSlice(Whole(&compact_keys),0u,(uint64_t)filled * width * 2u),
		SparkTensorSlice(Whole(&compact_values),0u,(uint64_t)filled * width * 2u),&store),"kv_store indexer attention packed");
	paged.sequence_of_row = Whole(&sequence);
	paged.positions = Whole(&positions);
	packed.sequence_of_row = Whole(&compact_sequence);
	packed.positions = Whole(&compact_positions);
	memset(&params,0,sizeof(params));
	params.rows = ROWS;
	params.heads = heads;
	params.kv_heads = kv;
	params.head_dimension = dim;
	params.page_slots = ATT_SLOTS;
	params.pages_per_sequence = pages;
	params.pool_pages = pool_pages;
	params.query_stride = params.output_stride = heads * dim;
	params.scale = (float)(1.0 / sqrt((double)dim));
	params.has_sinks = 1u;
	dense_params = params;
	dense_params.pages_per_sequence = compact_pages;
	dense_params.pool_pages = compact_pool_pages;
	Run(SparkOpsAttention(&ops,queue,&packed,Whole(&query),Whole(&query),&sink_tensor,Whole(&partial),Whole(&dense),&dense_params,cp,cs),
		"attention over packed chosen keys");
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted;
		memset(check,0,sizeof(*check));
		if ( pass == 1u )
			sel[10] += 1u;
		if ( !Run(SparkIndexerAttention(&ops,queue,&paged,Whole(&query),Whole(&query),&sink_tensor,Whole(&selected),TOPK,1u,Whole(&partial),
			Whole(&gathered),&params),"indexer_attention") )
			break;
		for ( i = 0u; i < ROWS * heads * dim; i++ )
			Observe(check,Bf16(gv[i]),Bf16(dv[i]),0.0);
	}
	snprintf(shape,sizeof(shape),"4 rows, %u heads / %u kv x %u, 2,051 gathered keys, sinks",heads,kv,dim);
	Report("indexer_attention",shape,&clean,&corrupted,"bit-identical to decode attention over the chosen keys packed into their own pages; the control moves one chosen key");
	SparkDeviceFree(&pool);
	SparkDeviceFree(&table);
	SparkDeviceFree(&fill_sequence);
	SparkDeviceFree(&fill_positions);
	SparkDeviceFree(&keys);
	SparkDeviceFree(&values);
	SparkDeviceFree(&compact);
	SparkDeviceFree(&compact_table);
	SparkDeviceFree(&compact_keys);
	SparkDeviceFree(&compact_values);
	SparkDeviceFree(&compact_fill_sequence);
	SparkDeviceFree(&compact_fill_positions);
	SparkDeviceFree(&compact_sequence);
	SparkDeviceFree(&compact_positions);
	SparkDeviceFree(&query);
	SparkDeviceFree(&sinks);
	SparkDeviceFree(&sequence);
	SparkDeviceFree(&positions);
	SparkDeviceFree(&selected);
	SparkDeviceFree(&partial);
	SparkDeviceFree(&gathered);
	SparkDeviceFree(&dense);
}

static void TestIndexerStoreKeys(uint32_t norm, uint32_t gated, uint32_t rope_dimension)
{
	enum { DIM = 128u, ROWS = 6u, SEQUENCES = 2u, SLOTS = 64u, CONTEXT = 300u, STRIDE = 160u, SENTINEL = 0x7fc1u };
	static const uint32_t sequence_init[ROWS] = { 0u, 0u, 1u, 1u, 0u, 1u };
	static const uint32_t store_init[ROWS] = { 0u, 65u, 64u, 299u, SPARK_INDEXER_NONE, 130u };
	static const uint32_t rope_init[ROWS] = { 0u, 260u, 256u, 1196u, 7u, 520u };
	static const char *const norms[3] = { "no norm", "RMS norm", "LayerNorm with bias" };
	const uint32_t pages = (CONTEXT + SLOTS - 1u) / SLOTS, pool_pages = SEQUENCES * pages, pitch = gated != 0u ? 2u * DIM : DIM;
	const uint64_t pool_halfwords = (uint64_t)pool_pages * SLOTS * pitch;
	SparkIndexerShape shape;
	SparkIndexerCache cache;
	SparkHeadRopeParams rope;
	SparkDeviceBuffer pool, table, keys, gates, weight, bias, sequence, rope_positions, store_positions;
	uint16_t *pv = (uint16_t *)Shared(&pool,pool_halfwords * 2u,"indexer store pool");
	uint32_t *tv = (uint32_t *)Shared(&table,pool_pages * 4u,"indexer store table");
	uint16_t *kv = (uint16_t *)Shared(&keys,ROWS * STRIDE * 2u,"indexer store keys");
	uint16_t *gv = (uint16_t *)Shared(&gates,ROWS * DIM * 2u,"indexer store gates");
	float *wv = (float *)Shared(&weight,DIM * 4u,"indexer store norm weight");
	float *bv = (float *)Shared(&bias,DIM * 4u,"indexer store norm bias");
	uint32_t *sq = (uint32_t *)Shared(&sequence,ROWS * 4u,"indexer store sequence");
	uint32_t *rp = (uint32_t *)Shared(&rope_positions,ROWS * 4u,"indexer store rope positions");
	uint32_t *sp = (uint32_t *)Shared(&store_positions,ROWS * 4u,"indexer store positions");
	uint8_t *written = (uint8_t *)calloc(pool_halfwords,1u);
	const SparkTensor weight_tensor = Whole(&weight), bias_tensor = Whole(&bias);
	double expect[ROWS][DIM], bound[ROWS][DIM];
	Check clean, corrupted;
	char text[96];
	uint32_t pass, row, i;
	uint64_t j;
	for ( i = 0u; i < pool_pages; i++ )
		tv[i] = pool_pages - 1u - i;
	for ( row = 0u; row < ROWS; row++ )
	{
		sq[row] = sequence_init[row];
		rp[row] = rope_init[row];
		sp[row] = store_init[row];
		for ( i = 0u; i < STRIDE; i++ )
			kv[row * STRIDE + i] = ToBf16((float)(Normal() + (norm == SPARK_INDEXER_NORM_LAYER ? 0.75 : 0.0)));
	}
	FillBf16(gv,ROWS * DIM,1.0);
	for ( i = 0u; i < DIM; i++ )
	{
		wv[i] = (float)(1.0 + 0.25 * Normal());
		bv[i] = (float)(0.25 * Normal());
	}
	memset(&shape,0,sizeof(shape));
	shape.heads = 1u;
	shape.head_dimension = DIM;
	shape.key_norm = norm;
	shape.key_norm_epsilon = 1e-6f;
	shape.key_stride = STRIDE;
	memset(&cache,0,sizeof(cache));
	cache.pool = Whole(&pool);
	cache.page_table = Whole(&table);
	cache.page_slots = SLOTS;
	cache.pages_per_sequence = pages;
	cache.pool_pages = pool_pages;
	cache.sequences = SEQUENCES;
	memset(&rope,0,sizeof(rope));
	rope.rope_dimension = rope_dimension;
	rope.rope_rounding = SPARK_ROPE_ROUNDING_FP32;
	rope.scale = 1.0f;
	for ( i = 0u; i < rope_dimension / 2u; i++ )
		rope.inverse_frequency[i] = (float)pow(10000.0,-2.0 * i / rope_dimension);
	for ( row = 0u; row < ROWS; row++ )
	{
		double x[DIM], n[DIM], slack[DIM], total = 0.0, squares = 0.0, mean, inverse;
		const uint32_t half = rope_dimension / 2u;
		if ( store_init[row] == SPARK_INDEXER_NONE )
			continue;
		for ( i = 0u; i < DIM; i++ )
		{
			x[i] = Bf16(kv[row * STRIDE + i]);
			total += x[i];
			squares += x[i] * x[i];
		}
		mean = norm == SPARK_INDEXER_NORM_LAYER ? total / DIM : 0.0;
		inverse = norm == SPARK_INDEXER_NORM_NONE ? 1.0 : 1.0 / sqrt(squares / DIM - mean * mean + 1e-6);
		for ( i = 0u; i < DIM; i++ )
		{
			n[i] = norm == SPARK_INDEXER_NORM_NONE ? x[i] : (x[i] - mean) * inverse * wv[i] + (norm == SPARK_INDEXER_NORM_LAYER ? bv[i] : 0.0);
			slack[i] = norm == SPARK_INDEXER_NORM_NONE ? 0.0 : UNIT_BF16 * fabs(n[i]) + 4.0 * Gamma(2.0 * DIM + 8.0) * (fabs(x[i]) + fabs(mean)) * inverse * fabs(wv[i]) +
				2.0 * UNIT_F32 * fabs(bv[i]);
		}
		for ( i = 0u; i < DIM; i++ )
			if ( i < rope_dimension )
			{
				const uint32_t mate = i < half ? i + half : i - half;
				const double angle = (double)((float)rope_init[row] * rope.inverse_frequency[i % half]), c = cos(angle), s = sin(angle);
				expect[row][i] = i < half ? n[i] * c - n[mate] * s : n[mate] * s + n[i] * c;
				bound[row][i] = UNIT_BF16 * fabs(expect[row][i]) + slack[i] * fabs(c) + slack[mate] * fabs(s) + (4.0 * FUNCTION_ERROR + Gamma(4.0)) * (fabs(n[i]) + fabs(n[mate]));
			}
			else
			{
				expect[row][i] = n[i];
				bound[row][i] = slack[i];
			}
	}
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted;
		memset(check,0,sizeof(*check));
		memset(written,0,pool_halfwords);
		for ( j = 0u; j < pool_halfwords; j++ )
			pv[j] = SENTINEL;
		if ( pass == 1u )
			kv[1u * STRIDE + 3u] = ToBf16(Bf16(kv[1u * STRIDE + 3u]) + 16.0f);
		if ( !Run(gated != 0u ?
			SparkIndexerStoreGatedKeys(&ops,queue,&cache,Whole(&keys),Whole(&gates),norm != SPARK_INDEXER_NORM_NONE ? &weight_tensor : 0,
				norm == SPARK_INDEXER_NORM_LAYER ? &bias_tensor : 0,rope_dimension != 0u ? &rope : 0,Whole(&sequence),Whole(&rope_positions),
				Whole(&store_positions),&shape,ROWS) :
			SparkIndexerStoreKeys(&ops,queue,&cache,Whole(&keys),norm != SPARK_INDEXER_NORM_NONE ? &weight_tensor : 0,
				norm == SPARK_INDEXER_NORM_LAYER ? &bias_tensor : 0,rope_dimension != 0u ? &rope : 0,Whole(&sequence),Whole(&rope_positions),
				Whole(&store_positions),&shape,ROWS),"indexer_store_keys") )
			break;
		for ( row = 0u; row < ROWS; row++ )
		{
			uint64_t slot;
			if ( store_init[row] == SPARK_INDEXER_NONE )
				continue;
			slot = (uint64_t)tv[sequence_init[row] * pages + store_init[row] / SLOTS] * SLOTS * pitch + (uint64_t)(store_init[row] % SLOTS) * pitch;
			for ( i = 0u; i < DIM; i++ )
			{
				Observe(check,Bf16(pv[slot + i]),expect[row][i],bound[row][i]);
				written[slot + i] = 1u;
				if ( gated != 0u )
				{
					Observe(check,(double)pv[slot + DIM + i],(double)gv[row * DIM + i],0.0);
					written[slot + DIM + i] = 1u;
				}
			}
		}
		for ( j = 0u; j < pool_halfwords; j++ )
			if ( written[j] == 0u )
				Observe(check,(double)pv[j],(double)SENTINEL,0.0);
	}
	snprintf(text,sizeof(text),"6 rows x 128, %s, %s, rope %u, one skipped row",norms[norm],gated != 0u ? "gated" : "plain",rope_dimension);
	Report("indexer_store_keys",text,&clean,&corrupted,"the norm bound in bf16 through the FP32 rotation; gates copied exactly; every other slot untouched; the control moves one key");
	free(written);
	SparkDeviceFree(&pool);
	SparkDeviceFree(&table);
	SparkDeviceFree(&keys);
	SparkDeviceFree(&gates);
	SparkDeviceFree(&weight);
	SparkDeviceFree(&bias);
	SparkDeviceFree(&sequence);
	SparkDeviceFree(&rope_positions);
	SparkDeviceFree(&store_positions);
}

static void TestIndexerPoolKeys(void)
{
	enum { DIM = 128u, STRIDE = 640u, RATIO = 4u, SPAN = RATIO - 1u, SEQUENCES = 2u, ROWS = 7u };
	static const uint32_t begin_init[SEQUENCES + 1u] = { 0u, 5u, 7u }, state_init[SEQUENCES] = { 1u, 0u };
	SparkIndexerShape shape;
	SparkOpsSequences sequences;
	SparkDeviceBuffer window, state_index, row_begin, keys, pooled;
	uint16_t *wv = (uint16_t *)Shared(&window,SEQUENCES * SPAN * DIM * 2u,"indexer pool window");
	uint16_t *kv = (uint16_t *)Shared(&keys,ROWS * STRIDE * 2u,"indexer pool keys");
	uint16_t *ov = (uint16_t *)Shared(&pooled,ROWS * DIM * 2u,"indexer pool pooled");
	uint32_t *si = (uint32_t *)Shared(&state_index,SEQUENCES * 4u,"indexer pool state index");
	uint32_t *rb = (uint32_t *)Shared(&row_begin,(SEQUENCES + 1u) * 4u,"indexer pool row begin");
	uint16_t saved[SEQUENCES * SPAN * DIM], committed[SEQUENCES * SPAN * DIM], expect[ROWS * DIM];
	Check clean, corrupted;
	uint32_t pass, s, d, i, k, commit;
	FillBf16(wv,SEQUENCES * SPAN * DIM,1.0);
	FillBf16(kv,ROWS * STRIDE,1.0);
	memcpy(saved,wv,sizeof(saved));
	for ( s = 0u; s < SEQUENCES; s++ )
		si[s] = state_init[s];
	for ( s = 0u; s <= SEQUENCES; s++ )
		rb[s] = begin_init[s];
	memset(&shape,0,sizeof(shape));
	shape.heads = 1u;
	shape.head_dimension = DIM;
	shape.key_ratio = RATIO;
	shape.key_stride = STRIDE;
	memset(&sequences,0,sizeof(sequences));
	sequences.state_index = Whole(&state_index);
	sequences.row_begin = Whole(&row_begin);
	sequences.sequences = SEQUENCES;
	for ( s = 0u; s < SEQUENCES; s++ )
		for ( d = 0u; d < DIM; d++ )
		{
			const uint32_t begin = begin_init[s], count = begin_init[s + 1u] - begin;
			uint16_t history[SPAN + ROWS];
			for ( i = 0u; i < SPAN; i++ )
				history[i] = saved[(state_init[s] * SPAN + i) * DIM + d];
			for ( i = 0u; i < count; i++ )
				history[SPAN + i] = kv[(begin + i) * STRIDE + d];
			for ( i = 0u; i < count; i++ )
			{
				float sum = 0.0f;
				for ( k = 0u; k < RATIO; k++ )
					sum += Bf16(history[i + k]);
				expect[(begin + i) * DIM + d] = ToBf16(sum / (float)RATIO);
			}
			for ( i = 0u; i < SPAN; i++ )
				committed[(state_init[s] * SPAN + i) * DIM + d] = history[count + i];
		}
	memset(&clean,0,sizeof(clean));
	memset(&corrupted,0,sizeof(corrupted));
	for ( commit = 0u; commit < 2u; commit++ )
	{
		memcpy(wv,saved,sizeof(saved));
		sequences.commit = commit;
		if ( !Run(SparkIndexerPoolKeys(&ops,queue,Whole(&window),&sequences,Whole(&keys),Whole(&pooled),&shape,ROWS),"indexer_pool_keys") )
			break;
		for ( i = 0u; i < ROWS * DIM; i++ )
			Observe(&clean,(double)ov[i],(double)expect[i],0.0);
		for ( i = 0u; i < SEQUENCES * SPAN * DIM; i++ )
			Observe(&clean,(double)wv[i],(double)(commit != 0u ? committed[i] : saved[i]),0.0);
	}
	for ( pass = 0u; pass < 1u; pass++ )
	{
		memcpy(wv,saved,sizeof(saved));
		sequences.commit = 0u;
		kv[2u * STRIDE + 5u] = ToBf16(Bf16(kv[2u * STRIDE + 5u]) + 8.0f);
		if ( !Run(SparkIndexerPoolKeys(&ops,queue,Whole(&window),&sequences,Whole(&keys),Whole(&pooled),&shape,ROWS),"indexer_pool_keys control") )
			break;
		for ( i = 0u; i < ROWS * DIM; i++ )
			Observe(&corrupted,(double)ov[i],(double)expect[i],0.0);
	}
	Report("indexer_pool_keys","2 sequences, 5 + 2 rows of 640-wide keys, pools of 4, staged and committed",&clean,&corrupted,
		"exact: bf16 of the FP32 sum of the last four raw keys in position order / 4; the window keeps the last three on commit; the control moves one key");
	SparkDeviceFree(&window);
	SparkDeviceFree(&state_index);
	SparkDeviceFree(&row_begin);
	SparkDeviceFree(&keys);
	SparkDeviceFree(&pooled);
}

static void TestIndexerScorePooled(void)
{
	enum { DIM = 128u, HEADS = 32u, RATIO = 4u, CONTEXT = 600u, SEQUENCES = 2u, ROWS = 4u, SLOTS = 64u };
	static const uint32_t sequence_init[ROWS] = { 0u, 0u, 1u, 1u }, position_init[ROWS] = { 599u, 302u, 7u, 2u };
	const uint32_t pages = (CONTEXT + SLOTS - 1u) / SLOTS, pool_pages = SEQUENCES * pages, pitch = 2u * DIM, stride = SparkIndexerScoreStride(CONTEXT / RATIO);
	const float scale = 0.08838834764831845f, weight_scale = 0.17677669529663687f;
	SparkIndexerShape shape;
	SparkIndexerCache cache;
	SparkDeviceBuffer pool, table, query, weights, ape, sequence, positions, scores;
	uint16_t *pv = (uint16_t *)Shared(&pool,(uint64_t)pool_pages * SLOTS * pitch * 2u,"indexer pooled pool");
	uint32_t *tv = (uint32_t *)Shared(&table,pool_pages * 4u,"indexer pooled table");
	uint16_t *qv = (uint16_t *)Shared(&query,(uint64_t)ROWS * HEADS * DIM * 2u,"indexer pooled query");
	uint16_t *wv = (uint16_t *)Shared(&weights,ROWS * HEADS * 2u,"indexer pooled weights");
	float *av = (float *)Shared(&ape,RATIO * DIM * 4u,"indexer pooled ape");
	uint32_t *sq = (uint32_t *)Shared(&sequence,ROWS * 4u,"indexer pooled sequence");
	uint32_t *ps = (uint32_t *)Shared(&positions,ROWS * 4u,"indexer pooled positions");
	float *sv = (float *)Shared(&scores,SparkIndexerScoreBytes(ROWS,stride),"indexer pooled scores");
	double *expect = (double *)malloc((uint64_t)ROWS * stride * sizeof(double)), *bound = (double *)malloc((uint64_t)ROWS * stride * sizeof(double));
	Check clean, corrupted;
	uint32_t pass, row, pooled, h, d, i;
	FillBf16(pv,(uint64_t)pool_pages * SLOTS * pitch,1.0);
	FillBf16(qv,(uint64_t)ROWS * HEADS * DIM,1.0);
	FillBf16(wv,ROWS * HEADS,0.125);
	for ( i = 0u; i < RATIO * DIM; i++ )
		av[i] = (float)(0.5 * Normal());
	for ( i = 0u; i < pool_pages; i++ )
		tv[i] = pool_pages - 1u - i;
	for ( row = 0u; row < ROWS; row++ )
	{
		sq[row] = sequence_init[row];
		ps[row] = position_init[row];
	}
	memset(&shape,0,sizeof(shape));
	shape.heads = HEADS;
	shape.head_dimension = DIM;
	shape.score_scale = scale;
	shape.topk = 512u;
	shape.key_ratio = RATIO;
	shape.weight_scale = weight_scale;
	memset(&cache,0,sizeof(cache));
	cache.pool = Whole(&pool);
	cache.page_table = Whole(&table);
	cache.page_slots = SLOTS;
	cache.pages_per_sequence = pages;
	cache.pool_pages = pool_pages;
	cache.sequences = SEQUENCES;
	for ( row = 0u; row < ROWS; row++ )
		for ( pooled = 0u; pooled < (position_init[row] + 1u) / RATIO; pooled++ )
		{
			double key[DIM], size[DIM], total = 0.0, magnitude = 0.0;
			for ( d = 0u; d < DIM; d++ )
			{
				double logits[RATIO], top = -INFINITY, sum = 0.0;
				const uint16_t *slot[RATIO];
				for ( i = 0u; i < RATIO; i++ )
				{
					const uint32_t position = pooled * RATIO + i;
					slot[i] = pv + (uint64_t)tv[sequence_init[row] * pages + position / SLOTS] * SLOTS * pitch + (uint64_t)(position % SLOTS) * pitch;
					logits[i] = Bf16(slot[i][DIM + d]) + (double)av[i * DIM + d];
					top = fmax(top,logits[i]);
				}
				for ( i = 0u; i < RATIO; i++ )
					sum += exp(logits[i] - top);
				key[d] = size[d] = 0.0;
				for ( i = 0u; i < RATIO; i++ )
				{
					key[d] += exp(logits[i] - top) / sum * Bf16(slot[i][d]);
					size[d] += exp(logits[i] - top) / sum * fabs(Bf16(slot[i][d]));
				}
			}
			for ( h = 0u; h < HEADS; h++ )
			{
				const uint16_t *q = qv + ((uint64_t)row * HEADS + h) * DIM;
				double dot = 0.0, span = 0.0;
				for ( d = 0u; d < DIM; d++ )
				{
					dot += Bf16(q[d]) * key[d];
					span += fabs(Bf16(q[d])) * size[d];
				}
				total += fmax(dot * scale,0.0) * Bf16(wv[row * HEADS + h]) * weight_scale;
				magnitude += span * scale * fabs(Bf16(wv[row * HEADS + h])) * weight_scale;
			}
			expect[row * stride + pooled] = total;
			bound[row * stride + pooled] = (Gamma(DIM + HEADS + RATIO + 8.0) + 16.0 * FUNCTION_ERROR) * magnitude;
		}
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted;
		memset(check,0,sizeof(*check));
		if ( pass == 1u )
		{
			uint16_t *slot = pv + (uint64_t)tv[0u * pages + 9u / SLOTS] * SLOTS * pitch + (uint64_t)(9u % SLOTS) * pitch;
			for ( d = 0u; d < 4u; d++ )
				slot[d] = ToBf16(Bf16(slot[d]) + 16.0f);
		}
		if ( !Run(SparkIndexerScorePooled(&ops,queue,&cache,Whole(&query),Whole(&weights),Whole(&ape),Whole(&sequence),Whole(&positions),Whole(&scores),&shape,ROWS,
			stride),"indexer_score_pooled") )
			break;
		for ( row = 0u; row < ROWS; row++ )
			for ( pooled = 0u; pooled < stride; pooled++ )
			{
				const float got = sv[(uint64_t)row * stride + pooled];
				if ( pooled < (position_init[row] + 1u) / RATIO )
					Observe(check,got,expect[row * stride + pooled],bound[row * stride + pooled]);
				else
					Observe(check,isinf(got) && got < 0.0f ? 0.0 : 1.0,0.0,0.0);
			}
	}
	Report("indexer_score_pooled","4 rows, 32 heads x 128, pools of 4 gated by softmax(gate + ape), weight scale",&clean,&corrupted,
		"gamma_(128 + 32 + 4 + 8) + 16 exp errors over sum_h |w| s sum_d |q| sum_i mix_i |k|; -inf past each row's closed pools; the control moves one key");
	free(expect);
	free(bound);
	SparkDeviceFree(&pool);
	SparkDeviceFree(&table);
	SparkDeviceFree(&query);
	SparkDeviceFree(&weights);
	SparkDeviceFree(&ape);
	SparkDeviceFree(&sequence);
	SparkDeviceFree(&positions);
	SparkDeviceFree(&scores);
}

static void TestIndexerScorePooledNorm(void)
{
	enum { DIM = 128u, HEADS = 32u, RATIO = 4u, ROPE = 64u, CONTEXT = 256u, SEQUENCES = 2u, ROWS = 4u, SLOTS = 64u };
	static const uint32_t sequence_init[ROWS] = { 0u, 0u, 1u, 1u }, position_init[ROWS] = { 255u, 130u, 7u, 2u };
	const uint32_t pages = (CONTEXT + SLOTS - 1u) / SLOTS, pool_pages = SEQUENCES * pages, pitch = 2u * DIM, stride = SparkIndexerScoreStride(CONTEXT / RATIO);
	SparkIndexerShape shape;
	SparkIndexerCache cache;
	SparkHeadRopeParams rope;
	SparkDeviceBuffer pool, table, query, weights, ape, norm_w, norm_b, sequence, positions, scores;
	uint16_t *pv = (uint16_t *)Shared(&pool,(uint64_t)pool_pages * SLOTS * pitch * 2u,"indexer pooled norm pool");
	uint32_t *tv = (uint32_t *)Shared(&table,pool_pages * 4u,"indexer pooled norm table");
	uint16_t *qv = (uint16_t *)Shared(&query,(uint64_t)ROWS * HEADS * DIM * 2u,"indexer pooled norm query");
	uint16_t *wv = (uint16_t *)Shared(&weights,ROWS * HEADS * 2u,"indexer pooled norm weights");
	float *av = (float *)Shared(&ape,RATIO * DIM * 4u,"indexer pooled norm ape");
	float *nw = (float *)Shared(&norm_w,DIM * 4u,"indexer pooled norm w");
	float *nb = (float *)Shared(&norm_b,DIM * 4u,"indexer pooled norm b");
	uint32_t *sq = (uint32_t *)Shared(&sequence,ROWS * 4u,"indexer pooled norm sequence");
	uint32_t *ps = (uint32_t *)Shared(&positions,ROWS * 4u,"indexer pooled norm positions");
	float *sv = (float *)Shared(&scores,SparkIndexerScoreBytes(ROWS,stride),"indexer pooled norm scores");
	double *expect = (double *)malloc((uint64_t)ROWS * stride * sizeof(double)), *bound = (double *)malloc((uint64_t)ROWS * stride * sizeof(double));
	Check clean, corrupted;
	uint32_t pass, row, pooled, h, d, i;
	FillBf16(pv,(uint64_t)pool_pages * SLOTS * pitch,1.0);
	FillBf16(qv,(uint64_t)ROWS * HEADS * DIM,1.0);
	FillBf16(wv,ROWS * HEADS,0.125);
	for ( i = 0u; i < RATIO * DIM; i++ )
		av[i] = (float)(0.5 * Normal());
	for ( d = 0u; d < DIM; d++ )
	{
		nw[d] = (float)(0.8 + 0.4 * ((double)(d % 7u) / 6.0));
		nb[d] = (float)(-0.2 + 0.4 * ((double)(d % 5u) / 4.0));
	}
	for ( i = 0u; i < pool_pages; i++ )
		tv[i] = pool_pages - 1u - i;
	for ( row = 0u; row < ROWS; row++ )
	{
		sq[row] = sequence_init[row];
		ps[row] = position_init[row];
	}
	memset(&shape,0,sizeof(shape));
	shape.heads = HEADS;
	shape.head_dimension = DIM;
	shape.key_norm = SPARK_INDEXER_NORM_LAYER;
	shape.key_norm_epsilon = 1.0e-6f;
	shape.score_scale = 1.0f;
	shape.topk = 512u;
	shape.key_ratio = RATIO;
	shape.weight_scale = 1.0f;
	memset(&rope,0,sizeof(rope));
	rope.heads = 1u;
	rope.head_dimension = rope.rope_dimension = ROPE;
	rope.interleaved = 1u;
	rope.rope_rounding = SPARK_ROPE_ROUNDING_TERMS;
	rope.scale = 1.0f;
	for ( i = 0u; i < ROPE / 2u; i++ )
		rope.inverse_frequency[i] = (float)(1.0 / pow(20000000.0,(double)(2u * i) / (double)ROPE));
	memset(&cache,0,sizeof(cache));
	cache.pool = Whole(&pool);
	cache.page_table = Whole(&table);
	cache.page_slots = SLOTS;
	cache.pages_per_sequence = pages;
	cache.pool_pages = pool_pages;
	cache.sequences = SEQUENCES;
	for ( row = 0u; row < ROWS; row++ )
		for ( pooled = 0u; pooled < (position_init[row] + 1u) / RATIO; pooled++ )
		{
			double key[DIM], normed[DIM], rot[DIM], mean = 0.0, var = 0.0, inv, total = 0.0, magnitude = 0.0;
			for ( d = 0u; d < DIM; d++ )
			{
				double logits[RATIO], top = -INFINITY, sum = 0.0;
				const uint16_t *slot[RATIO];
				for ( i = 0u; i < RATIO; i++ )
				{
					const uint32_t position = pooled * RATIO + i;
					slot[i] = pv + (uint64_t)tv[sequence_init[row] * pages + position / SLOTS] * SLOTS * pitch + (uint64_t)(position % SLOTS) * pitch;
					logits[i] = Bf16(slot[i][DIM + d]) + (double)av[i * DIM + d];
					top = fmax(top,logits[i]);
				}
				for ( i = 0u; i < RATIO; i++ )
					sum += exp(logits[i] - top);
				key[d] = 0.0;
				for ( i = 0u; i < RATIO; i++ )
					key[d] += exp(logits[i] - top) / sum * Bf16(slot[i][d]);
				key[d] = Bf16(ToBf16((float)key[d]));
				mean += key[d];
			}
			mean /= (double)DIM;
			for ( d = 0u; d < DIM; d++ )
				var += (key[d] - mean) * (key[d] - mean);
			inv = 1.0 / sqrt(var / (double)DIM + (double)shape.key_norm_epsilon);
			for ( d = 0u; d < DIM; d++ )
				normed[d] = Bf16(ToBf16((float)((key[d] - mean) * inv * (double)nw[d] + (double)nb[d])));
			for ( d = 0u; d < DIM; d++ )
				rot[d] = normed[d];
			for ( i = 0u; i < ROPE / 2u; i++ )
			{
				const double ang = (double)(pooled * RATIO) * (double)rope.inverse_frequency[i];
				const double c = cos(ang), s = sin(ang), a = normed[2u * i], b = normed[2u * i + 1u];
				rot[2u * i] = Bf16(ToBf16((float)(a * c - b * s)));
				rot[2u * i + 1u] = Bf16(ToBf16((float)(b * c + a * s)));
			}
			for ( h = 0u; h < HEADS; h++ )
			{
				const uint16_t *q = qv + ((uint64_t)row * HEADS + h) * DIM;
				double dot = 0.0, span = 0.0;
				for ( d = 0u; d < DIM; d++ )
				{
					dot += Bf16(q[d]) * rot[d];
					span += fabs(Bf16(q[d])) * fabs(rot[d]);
				}
				total += fmax(dot,0.0) * Bf16(wv[row * HEADS + h]);
				magnitude += span * fabs(Bf16(wv[row * HEADS + h]));
			}
			expect[row * stride + pooled] = total;
			bound[row * stride + pooled] = 0.005 * magnitude + 1.0e-3;
		}
	const SparkTensor tw = Whole(&norm_w), tb = Whole(&norm_b);
	const SparkIndexerPooledNorm pnorm = { &tw, &tb, &rope };
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted;
		memset(check,0,sizeof(*check));
		if ( pass == 1u )
			for ( d = 0u; d < 4u; d++ )
				nw[d] += 8.0f;
		if ( !Run(SparkIndexerScorePooledNorm(&ops,queue,&cache,Whole(&query),Whole(&weights),Whole(&ape),&pnorm,Whole(&sequence),Whole(&positions),Whole(&scores),&shape,ROWS,
			stride),"indexer_score_pooled_norm") )
			break;
		for ( row = 0u; row < ROWS; row++ )
			for ( pooled = 0u; pooled < stride; pooled++ )
			{
				const float got = sv[(uint64_t)row * stride + pooled];
				if ( pooled < (position_init[row] + 1u) / RATIO )
					Observe(check,got,expect[row * stride + pooled],bound[row * stride + pooled]);
				else
					Observe(check,isinf(got) && got < 0.0f ? 0.0 : 1.0,0.0,0.0);
			}
	}
	Report("indexer_score_pooled_norm","4 rows, 32 heads x 128, pools of 4 + LayerNorm + leading interleaved RoPE",&clean,&corrupted,
		"post-pool LayerNorm and leading interleaved RoPE at block start position; -inf past closed pools; control perturbs norm weight");
	free(expect);
	free(bound);
	SparkDeviceFree(&pool);
	SparkDeviceFree(&table);
	SparkDeviceFree(&query);
	SparkDeviceFree(&weights);
	SparkDeviceFree(&ape);
	SparkDeviceFree(&norm_w);
	SparkDeviceFree(&norm_b);
	SparkDeviceFree(&sequence);
	SparkDeviceFree(&positions);
	SparkDeviceFree(&scores);
}

static void TestIndexerAttentionExtra(uint32_t heads)
{
	enum { DIM = 512u, CONTEXT = 3000u, ROWS = 4u, RATIO = 4u, WINDOW = 128u, CHOSEN = 400u, LATE = 2u, TOPK = 512u, COMPRESSED = CONTEXT / RATIO };
	static const uint32_t position_init[ROWS] = { 2999u, 1500u, 700u, 5u };
	const uint32_t pages = (CONTEXT + ATT_SLOTS - 1u) / ATT_SLOTS, pool_pages = ROWS * pages;
	const uint64_t layer_bytes = (uint64_t)pool_pages * ATT_SLOTS * 2u * DIM * 2u;
	SparkDeviceBuffer window_pool, extra_pool, packed_pool, table, window_keys, compressed_keys, packed_keys, fill_sequence, fill_positions;
	SparkDeviceBuffer query, sinks, sequence, positions, extra_positions, packed_positions, selected, partial, gathered, dense;
	uint16_t *wk = (uint16_t *)Shared(&window_keys,(uint64_t)ROWS * CONTEXT * DIM * 2u,"indexer extra window keys");
	uint16_t *ck = (uint16_t *)Shared(&compressed_keys,(uint64_t)ROWS * COMPRESSED * DIM * 2u,"indexer extra compressed keys");
	uint16_t *pk = (uint16_t *)Shared(&packed_keys,(uint64_t)ROWS * TOPK * DIM * 2u,"indexer extra packed keys");
	uint32_t *tv = (uint32_t *)Shared(&table,pool_pages * 4u,"indexer extra table");
	uint32_t *fs = (uint32_t *)Shared(&fill_sequence,ROWS * CONTEXT * 4u,"indexer extra fill sequence");
	uint32_t *fp = (uint32_t *)Shared(&fill_positions,ROWS * CONTEXT * 4u,"indexer extra fill positions");
	uint16_t *qv = (uint16_t *)Shared(&query,(uint64_t)ROWS * heads * DIM * 2u,"indexer extra query");
	float *sink = (float *)Shared(&sinks,heads * 4u,"indexer extra sinks");
	uint32_t *rs = (uint32_t *)Shared(&sequence,ROWS * 4u,"indexer extra sequence");
	uint32_t *rp = (uint32_t *)Shared(&positions,ROWS * 4u,"indexer extra positions");
	uint32_t *xp = (uint32_t *)Shared(&extra_positions,ROWS * 4u,"indexer extra compressed positions");
	uint32_t *pp = (uint32_t *)Shared(&packed_positions,ROWS * 4u,"indexer extra packed positions");
	uint32_t *sel = (uint32_t *)Shared(&selected,SparkIndexerSelectedBytes(ROWS,TOPK),"indexer extra selected");
	uint16_t *gv = (uint16_t *)Shared(&gathered,(uint64_t)ROWS * heads * DIM * 2u,"indexer extra gathered");
	uint16_t *dv = (uint16_t *)Shared(&dense,(uint64_t)ROWS * heads * DIM * 2u,"indexer extra dense");
	const SparkTensor sink_tensor = Whole(&sinks);
	SparkOpsPaged paged, extra, packed;
	SparkKvParams store;
	SparkAttentionParams params;
	Check clean, corrupted;
	char shape[96];
	uint32_t pass, row, i, filled = 0u;
	Shared(&window_pool,layer_bytes,"indexer extra window pool");
	Shared(&extra_pool,layer_bytes,"indexer extra compressed pool");
	Shared(&packed_pool,layer_bytes,"indexer extra packed pool");
	Shared(&partial,SparkIndexerAttentionExtraScratchBytes(ROWS,heads,CONTEXT,WINDOW,TOPK),"indexer extra partial");
	FillBf16(wk,(uint64_t)ROWS * CONTEXT * DIM,1.0);
	FillBf16(ck,(uint64_t)ROWS * COMPRESSED * DIM,1.0);
	FillBf16(qv,(uint64_t)ROWS * heads * DIM,1.0);
	for ( i = 0u; i < heads; i++ )
		sink[i] = (float)(2.0 * Normal());
	for ( i = 0u; i < pool_pages; i++ )
		tv[i] = pool_pages - 1u - i;
	for ( row = 0u; row < ROWS; row++ )
	{
		uint32_t *chosen = sel + (uint64_t)row * TOPK, visible = (position_init[row] + 1u) / RATIO, need = CHOSEN, count = 0u, j;
		for ( i = 0u; i < visible; i++ )
			if ( visible <= CHOSEN || NextRandom() % (visible - i) < need )
			{
				chosen[count++] = i;
				need -= need != 0u ? 1u : 0u;
			}
		for ( j = 0u; j < LATE; j++ )
			chosen[count + j] = visible + j;
		for ( j = count + LATE; j < TOPK; j++ )
			chosen[j] = SPARK_INDEXER_NONE;
		for ( j = 0u; j < count; j++ )
			memcpy(pk + ((uint64_t)row * TOPK + j) * DIM,ck + ((uint64_t)row * COMPRESSED + chosen[j]) * DIM,DIM * 2u);
		filled += count;
		rs[row] = row;
		rp[row] = position_init[row];
		xp[row] = visible - 1u;
		pp[row] = count - 1u;
	}
	memset(&paged,0,sizeof(paged));
	paged.page_table = Whole(&table);
	paged.sequence_of_row = Whole(&fill_sequence);
	paged.positions = Whole(&fill_positions);
	paged.page_slots = ATT_SLOTS;
	paged.pages_per_sequence = pages;
	paged.pool_pages = pool_pages;
	paged.kv_heads = 1u;
	extra = packed = paged;
	paged.pool = Whole(&window_pool);
	extra.pool = Whole(&extra_pool);
	packed.pool = Whole(&packed_pool);
	memset(&store,0,sizeof(store));
	store.kv_heads = 1u;
	store.head_dimension = DIM;
	store.page_slots = ATT_SLOTS;
	store.pages_per_sequence = pages;
	store.key_stride = store.value_stride = DIM;
	store.pool_pages = pool_pages;
	for ( i = 0u; i < ROWS * CONTEXT; i++ )
	{
		fs[i] = i / CONTEXT;
		fp[i] = i % CONTEXT;
	}
	store.rows = ROWS * CONTEXT;
	Run(SparkOpsKvStore(&ops,queue,&paged,Whole(&window_keys),Whole(&window_keys),&store),"kv_store indexer extra window");
	for ( i = 0u; i < ROWS * COMPRESSED; i++ )
	{
		fs[i] = i / COMPRESSED;
		fp[i] = i % COMPRESSED;
	}
	store.rows = ROWS * COMPRESSED;
	Run(SparkOpsKvStore(&ops,queue,&extra,Whole(&compressed_keys),Whole(&compressed_keys),&store),"kv_store indexer extra compressed");
	for ( i = 0u; i < ROWS * TOPK; i++ )
	{
		fs[i] = i / TOPK;
		fp[i] = i % TOPK;
	}
	store.rows = ROWS * TOPK;
	Run(SparkOpsKvStore(&ops,queue,&packed,Whole(&packed_keys),Whole(&packed_keys),&store),"kv_store indexer extra packed");
	paged.sequence_of_row = extra.sequence_of_row = packed.sequence_of_row = Whole(&sequence);
	paged.positions = Whole(&positions);
	extra.positions = Whole(&extra_positions);
	packed.positions = Whole(&packed_positions);
	memset(&params,0,sizeof(params));
	params.rows = ROWS;
	params.heads = heads;
	params.kv_heads = 1u;
	params.head_dimension = DIM;
	params.page_slots = ATT_SLOTS;
	params.pages_per_sequence = pages;
	params.pool_pages = pool_pages;
	params.query_stride = params.output_stride = heads * DIM;
	params.scale = 0.04419417382415922f;
	params.has_sinks = 1u;
	params.window = WINDOW;
	Run(SparkOpsAttentionExtra(&ops,queue,&paged,&packed,Whole(&query),&sink_tensor,Whole(&partial),Whole(&dense),&params,rp,pp),
		"attention_extra over packed chosen keys");
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted;
		memset(check,0,sizeof(*check));
		if ( pass == 1u )
			sel[5] += 1u;
		if ( !Run(SparkIndexerAttentionExtra(&ops,queue,&paged,&extra,Whole(&query),&sink_tensor,Whole(&selected),TOPK,Whole(&partial),Whole(&gathered),
			&params,rp),"indexer_attention_extra") )
			break;
		for ( i = 0u; i < ROWS * heads * DIM; i++ )
			Observe(check,Bf16(gv[i]),Bf16(dv[i]),0.0);
	}
	snprintf(shape,sizeof(shape),"4 rows, %u heads x 512, window 128 plus 512 gathered of %u compressed keys, sinks",heads,filled);
	Report("indexer_attention_extra",shape,&clean,&corrupted,"bit-identical to the window-plus-compressed attention over the chosen keys packed into their own pages; the control moves one chosen key");
	SparkDeviceFree(&window_pool);
	SparkDeviceFree(&extra_pool);
	SparkDeviceFree(&packed_pool);
	SparkDeviceFree(&table);
	SparkDeviceFree(&window_keys);
	SparkDeviceFree(&compressed_keys);
	SparkDeviceFree(&packed_keys);
	SparkDeviceFree(&fill_sequence);
	SparkDeviceFree(&fill_positions);
	SparkDeviceFree(&query);
	SparkDeviceFree(&sinks);
	SparkDeviceFree(&sequence);
	SparkDeviceFree(&positions);
	SparkDeviceFree(&extra_positions);
	SparkDeviceFree(&packed_positions);
	SparkDeviceFree(&selected);
	SparkDeviceFree(&partial);
	SparkDeviceFree(&gathered);
	SparkDeviceFree(&dense);
}

static void TestIndexerCandidates(void)
{
	enum { ROWS = 3u, BLOCK = 8u, KEEP = 4u };
	static const uint32_t position_init[ROWS] = { 99u, 20u, 63u };
	const uint32_t stride = SparkIndexerScoreStride(100u), blocks = SparkIndexerBlockStride(stride, BLOCK);
	SparkIndexerShape shape;
	SparkDeviceBuffer scores, positions, block_scores, candidates;
	float *sv = (float *)Shared(&scores,(uint64_t)ROWS * stride * 4u,"indexer candidate scores");
	uint32_t *pv = (uint32_t *)Shared(&positions,ROWS * 4u,"indexer candidate positions");
	uint32_t *cv = (uint32_t *)Shared(&candidates,ROWS * KEEP * 4u,"indexer candidate list");
	float *original = (float *)malloc((uint64_t)ROWS * stride * sizeof(float)), *expect = (float *)malloc((uint64_t)ROWS * stride * sizeof(float));
	float *best = (float *)malloc((uint64_t)blocks * sizeof(float));
	uint32_t expected_list[ROWS * KEEP], pass, row, i, b, other;
	Check clean, corrupted;
	Shared(&block_scores,(uint64_t)ROWS * blocks * 4u,"indexer candidate blocks");
	memset(&shape,0,sizeof(shape));
	shape.heads = 1u;
	shape.head_dimension = 64u;
	shape.key_ratio = 1u;
	for ( row = 0u; row < ROWS; row++ )
	{
		pv[row] = position_init[row];
		for ( i = 0u; i < stride; i++ )
			original[row * stride + i] = i <= position_init[row] ? (float)(floor(4.0 * Normal()) / 4.0) : -INFINITY;
	}
	for ( row = 0u; row < ROWS; row++ )
	{
		const uint32_t width = position_init[row] + 1u, count = (width + BLOCK - 1u) / BLOCK;
		for ( b = 0u; b < blocks; b++ )
		{
			best[b] = -INFINITY;
			for ( i = b * BLOCK; b < count && i < width && i < (b + 1u) * BLOCK; i++ )
				best[b] = fmaxf(best[b],original[row * stride + i]);
			if ( b + 1u == count )
				best[b] = INFINITY;
		}
		IndexerExpectTopk(best,blocks,KEEP,expected_list + row * KEEP);
		for ( i = 0u; i < stride; i++ )
		{
			uint32_t rank = 0u;
			b = i / BLOCK;
			for ( other = 0u; i < width && other < count; other++ )
				if ( IndexerTopkKey(best[other]) > IndexerTopkKey(best[b]) || (IndexerTopkKey(best[other]) == IndexerTopkKey(best[b]) && other < b) )
					rank++;
			expect[row * stride + i] = i >= width || count <= KEEP || rank < KEEP ? original[row * stride + i] : -INFINITY;
		}
	}
	for ( pass = 0u; pass < 2u; pass++ )
	{
		Check *check = pass == 0u ? &clean : &corrupted;
		memset(check,0,sizeof(*check));
		memcpy(sv,original,(uint64_t)ROWS * stride * sizeof(float));
		if ( pass == 1u )
			for ( b = 0u; b < 13u; b++ )
				if ( expect[b * BLOCK] == -INFINITY )
				{
					sv[b * BLOCK] = 1.0e6f;
					break;
				}
		if ( !Run(SparkIndexerCandidateBlocks(&ops,queue,Whole(&scores),Whole(&positions),Whole(&block_scores),Whole(&candidates),&shape,ROWS,stride,BLOCK,blocks,KEEP),
			"indexer_candidate_blocks") ||
			!Run(SparkIndexerApplyCandidates(&ops,queue,Whole(&scores),Whole(&positions),Whole(&candidates),&shape,ROWS,stride,BLOCK,KEEP),"indexer_apply_candidates") )
			break;
		for ( i = 0u; i < ROWS * KEEP; i++ )
			Observe(check,(double)cv[i],(double)expected_list[i],0.0);
		for ( i = 0u; i < ROWS * stride; i++ )
			Observe(check,IndexerTopkKey(sv[i]) == IndexerTopkKey(expect[i]) ? 0.0 : 1.0,0.0,0.0);
	}
	Report("indexer_candidates","3 rows, blocks of 8, keep 4 of 13 / 3 / 8 blocks, ties",&clean,&corrupted,
		"exact: CUDA's candidate mask (block maxima, the newest block kept, ties to the lower block) as the list and as -inf outside it; the control lifts one dropped block");
	free(original);
	free(expect);
	free(best);
	SparkDeviceFree(&scores);
	SparkDeviceFree(&positions);
	SparkDeviceFree(&block_scores);
	SparkDeviceFree(&candidates);
}

int main(int argc, char **argv)
{
	if ( argc > 1 && (receipt = fopen(argv[1],"w")) == 0 )
	{
		printf("FAIL cannot write %s\n",argv[1]);
		return(1);
	}
	if ( receipt != 0 )
		fputs("[\n",receipt);
	if ( SparkDeviceInitialize(0) == SPARK_STATUS_OK && strcmp(SparkDeviceGetProperties()->target,"metal.apple10") != 0 )
	{
		printf("SKIP test_metal_kernels (the kernel library needs an Apple family 10 GPU; this device is %s)\n",SparkDeviceGetProperties()->target);
		SparkDeviceShutdown();
		return(0);
	}
	if ( SparkDeviceGetProperties() == 0 || SparkDeviceQueueCreate(&queue,"kernel tests") != SPARK_STATUS_OK ||
		SparkDeviceOpsOpen(&ops,SPARK_KERNEL_LIBRARY) != SPARK_STATUS_OK )
	{
		printf("FAIL device setup: %s\n",SparkDeviceLastError()->text);
		return(1);
	}
	printf("device %s (%s), %u compute units\n",SparkDeviceGetProperties()->name,SparkDeviceGetProperties()->target,SparkDeviceGetProperties()->compute_units);
	TestGather();
	TestGatherSlice();
	TestSegmentedMap();
	TestRankKernels(8u,3u,2816u);
	TestRankKernels(2u,17u,1024u);
	TestRankKernels(8u,2u,65536u);
	TestRouteLocal();
	TestHeadGate(3u,10u,SPARK_HEAD_GATE_SOFTPLUS);
	TestHeadGate(17u,5u,SPARK_HEAD_GATE_SOFTPLUS);
	TestHeadGate(5u,4u,SPARK_HEAD_GATE_SIGMOID_BF16);
	{
		const uint64_t rng_saved = rng_state;
		TestHeadGateBiased(5u,4u,SPARK_HEAD_GATE_SIGMOID_BF16);
		TestHeadGateBiased(3u,8u,SPARK_HEAD_GATE_SIGMOID);
		rng_state = rng_saved;
	}
	TestHeadGateElements(3u,8u,0u);
	TestHeadGateElements(5u,1u,1u);
	TestLinearRoutedSkip(3u);
	TestTpPartialsF32(3u);
	TestRmsNormResidual(1u,0u);
	TestRmsNormResidual(64u,0u);
	TestRmsNormResidual(3u,1u);
	TestRmsNormGate(1u,0u,0u,0u);
	TestRmsNormGate(33u,0u,0u,0u);
	TestRmsNormGate(3u,1u,0u,0u);
	TestRmsNormGate(5u,1u,1u,0u);
	TestRmsNormGate(4u,1u,2u,0u);
	TestRmsNormGate(6u,1u,0u,1u);
	TestHeadRope(1u,24u,0u,512u,"24 query heads in the fused row");
	TestHeadRope(17u,4u,12288u,256u,"4 key heads in the fused row");
	{
		static const RopeCase sliding = { 256u, 256u, 128u, 10000.0, 1u, 1u, 0.0, 0.0, 0u, 0u, 0u, 0u }, full = { 512u, 512u, 64u, 1000000.0, 1u, 1u, 0.0, 0.0, 0u, 0u, 0u, 0u },
			value = { 512u, 0u, 0u, 1.0, 0u, 0u, 0.0, 0.0, 0u, 0u, 0u, 0u }, yarn = { 128u, 64u, 32u, 500000.0, 1u, 1u, 1.4852030263919618, 0.0, 0u, 0u, 0u, 0u },
			plain = { 128u, 64u, 32u, 500000.0, 1u, 0u, 1.4852030263919618, 0.0, 0u, 0u, 0u, 0u };
		TestHeadRopeCase(3u,16u,0u,256u,&sliding,"16 heads x 256, whole-head rope with bf16 terms, theta 1e4");
		TestHeadRopeCase(2u,2u,8192u,512u,&full,"2 heads x 512, 64 of 256 pairs rotated, bf16 terms, theta 1e6");
		TestHeadRopeCase(3u,10u,0u,128u,&yarn,"10 heads x 128, 64 dims rotated, bf16 terms of cos and sin times 1.485");
		TestHeadRopeCase(3u,10u,0u,128u,&plain,"10 heads x 128, 64 dims rotated in FP32, cos and sin times 1.485");
		TestHeadRopeCase(2u,2u,8192u,512u,&value,"2 heads x 512, weightless norm, no rope");
		{
			static const RopeCase latent = { 64u, 64u, 32u, 6000000.0, 0u, 0u, 0.0, 0.0, 1u, 576u, 1u, 0u };
			static const RopeCase trig = { 64u, 64u, 32u, 10000.0, 0u, SPARK_ROPE_ROUNDING_BF16_TRIG, 0.0, 0.0, 0u, 576u, 1u, 0u };
			TestHeadRopeCase(3u,8u,128u,192u,&latent,"8 heads, 64 interleaved dims of 192-wide heads into 576-wide rows, plain, theta 6e6");
			TestHeadRopeCase(3u,8u,128u,192u,&trig,"8 heads, 64 half-split dims of 192-wide heads, plain, bf16 cos and sin, one rounding, theta 1e4");
		}
	}
	{
		static const RopeCase sliding = { 128u, 128u, 64u, 500000.0, 0u, 1u, 0.0, 3.87, 0u, 0u, 0u, 0u }, full = { 128u, 0u, 0u, 1.0, 0u, 0u, 0.0, 3.87, 0u, 0u, 0u, 0u };
		TestHeadRopeCase(3u,32u,0u,128u,&sliding,"32 heads x 128, weightless, times 3.87, bf16-term rope, theta 5e5");
		TestHeadRopeCase(2u,32u,0u,128u,&full,"32 heads x 128, weightless, times 3.87, no rope");
	}
	{
		static const RopeCase rounded = { 128u, 64u, 32u, 500000.0, 1u, 1u, 0.0, 0.0, 0u, 0u, 0u, 1u };
		TestHeadRopeCase(3u,16u,0u,128u,&rounded,"16 heads x 128, bf16(bf16(x r) w) with a BF16 gain, 64 dims rotated with bf16 terms");
	}
	TestRmsNormWeightless(1u);
	TestRmsNormWeightless(9u);
	TestLinear(1u,5120u,16384u,0u,SPARK_PROJECTION_GEMV,UINT64_MAX);
	TestLinear(1u,5120u,96u,0u,SPARK_PROJECTION_GEMV,UINT64_MAX);
	TestLinear(1u,5120u,14336u,0u,SPARK_PROJECTION_GEMV,UINT64_MAX);
	TestLinear(1u,6144u,5120u,0u,SPARK_PROJECTION_GEMV,UINT64_MAX);
	TestLinear(1u,5120u,34816u,0u,SPARK_PROJECTION_GEMV,UINT64_MAX);
	TestLinear(3u,17408u,5120u,0u,SPARK_PROJECTION_GEMV,UINT64_MAX);
	TestLinear(7u,5120u,1000u,0u,SPARK_PROJECTION_GEMV,UINT64_MAX);
	TestLinear(8u,5120u,1000u,0u,SPARK_PROJECTION_GEMV,UINT64_MAX);
	TestLinear(2u,6144u,5120u,0u,SPARK_PROJECTION_GEMV,UINT64_MAX);
	TestLinear(4u,17408u,5120u,0u,SPARK_PROJECTION_GEMV,UINT64_MAX);
	TestLinear(5u,17408u,5120u,0u,SPARK_PROJECTION_GEMV,UINT64_MAX);
	TestLinear(16u,5120u,96u,0u,SPARK_PROJECTION_GEMV,UINT64_MAX);
	TestLinear(17u,6144u,5120u,0u,SPARK_PROJECTION_GEMV,UINT64_MAX);
	TestLinear(64u,5120u,34816u,0u,SPARK_PROJECTION_GEMV,20000u);
	TestLinear(2u,5120u,248320u,1u,SPARK_PROJECTION_GEMV,UINT64_MAX);
	TestLinear(1u,5120u,248320u,1u,SPARK_PROJECTION_GEMV,UINT64_MAX);
	TestLinear(130u,5120u,200u,0u,SPARK_PROJECTION_GEMV,UINT64_MAX);
	TestLinear(512u,5120u,16384u,0u,SPARK_PROJECTION_GEMV,20000u);
	TestLinear(512u,5120u,96u,0u,SPARK_PROJECTION_GEMV,UINT64_MAX);
	TestLinear(512u,6144u,5120u,0u,SPARK_PROJECTION_GEMV,20000u);
	TestLinear(512u,17408u,5120u,0u,SPARK_PROJECTION_GEMV,20000u);
	TestLinear(77u,17408u,5120u,0u,SPARK_PROJECTION_GEMV,20000u);
	TestLinear(2048u,5120u,34816u,0u,SPARK_PROJECTION_GEMV,20000u);
	TestLinear(64u,5120u,248320u,1u,SPARK_PROJECTION_GEMV,20000u);
	TestLinear(37u,160u,4096u,0u,SPARK_PROJECTION_GEMV,20000u);
	TestLinear(300u,160u,4096u,0u,SPARK_PROJECTION_ROW_TILES,20000u);
	{
		static const uint32_t shapes[][2] = { { 2816u, 4224u }, { 2112u, 2816u }, { 2816u, 8192u }, { 4096u, 2816u }, { 8192u, 2816u },
			{ 2816u, 1024u }, { 2816u, 128u }, { 704u, 2816u } }, row_counts[] = { 1u, 4u, 9u, 64u, 512u };
		uint32_t s, c;
		for ( s = 0u; s < sizeof(shapes) / sizeof(shapes[0]); s++ )
			for ( c = 0u; c < sizeof(row_counts) / sizeof(row_counts[0]); c++ )
				TestLinear(row_counts[c],shapes[s][0],shapes[s][1],0u,SPARK_PROJECTION_GEMV,20000u);
		TestLinear(1u,2816u,262144u,1u,SPARK_PROJECTION_GEMV,20000u);
		TestLinear(64u,2816u,262144u,1u,SPARK_PROJECTION_GEMV,20000u);
	}
	TestLinearRowIndependence(3u,64u,5120u,34816u,0u,SPARK_PROJECTION_GEMV,0u);
	TestLinearRowIndependence(2u,1u,5120u,248320u,1u,SPARK_PROJECTION_GEMV,0u);
	TestLinearRowIndependence(64u,5u,17408u,5120u,0u,SPARK_PROJECTION_GEMV,0u);
	TestLinearRowIndependence(16u,9u,5120u,96u,0u,SPARK_PROJECTION_GEMV,0u);
	TestLinearRowIndependence(32u,17u,5120u,16384u,0u,SPARK_PROJECTION_GEMV,0u);
	TestLinearRowIndependence(32u,16u,6144u,5120u,0u,SPARK_PROJECTION_GEMV,0u);
	TestLinearRowIndependence(40u,8u,5120u,248320u,1u,SPARK_PROJECTION_GEMV,0u);
	TestLinearRowIndependence(23u,1u,5120u,248320u,1u,SPARK_PROJECTION_GEMV,1u);
	TestLinearRowIndependence(13u,1u,5120u,34816u,0u,SPARK_PROJECTION_GEMV,1u);
	TestLinear(1u,5120u,34816u,0u,SPARK_PROJECTION_ROW_TILES,UINT64_MAX);
	TestLinear(2u,6144u,5120u,0u,SPARK_PROJECTION_ROW_TILES,UINT64_MAX);
	TestLinear(1u,5120u,248320u,1u,SPARK_PROJECTION_ROW_TILES,20000u);
	TestLinearRowIndependence(64u,1u,17408u,5120u,0u,SPARK_PROJECTION_ROW_TILES,1u);
	TestLinearRowIndependence(32u,1u,5120u,248320u,1u,SPARK_PROJECTION_ROW_TILES,1u);
	TestLinearRowIndependence(13u,2u,6144u,5120u,0u,SPARK_PROJECTION_ROW_TILES,0u);
	TestLinearFp8(1u,5120u,1000u,0u,UINT64_MAX,0u);
	TestLinearFp8(3u,17408u,512u,0u,20000u,0u);
	TestLinearFp8(8u,5120u,2048u,0u,20000u,0u);
	TestLinearFp8(16u,5120u,1000u,0u,20000u,0u);
	TestLinearFp8(64u,5120u,1000u,1u,20000u,0u);
	TestLinearFp8(17u,5120u,512u,0u,20000u,0u);
	TestLinearFp8(130u,5120u,512u,0u,20000u,0u);
	TestLinearFp8(1u,6144u,1000u,0u,UINT64_MAX,1u);
	TestLinearFp8(4u,2048u,1024u,0u,20000u,1u);
	TestLinearFp8(9u,6144u,512u,0u,20000u,1u);
	TestLinearFp8(64u,6144u,576u,1u,20000u,1u);
	TestLinearFp8(70u,6144u,512u,0u,20000u,1u);
	TestLinearRoutedFp8(2u,6144u,512u,1u);
	TestLinearRoutedFp8(1u,2048u,1024u,1u);
	TestLinearRoutedFp8(3u,6144u,512u,0u);
	TestLinearRoutedFp8(1u,2048u,6144u,0u);
	TestHcKernels(3u,8u);
	TestHcKernels(17u,8u);
	TestHcKernels(2u,4u);
	TestHcCombKernels(3u,0u);
	TestHcCombKernels(9u,0u);
	TestCausalConv();
	{
		const uint64_t rng_saved = rng_state;
		TestCausalConvTree();
		rng_state = rng_saved;
	}
	TestCausalConvOnce(1u);
	TestCausalConvOnce(0u);
	TestDeltaPrenorm();
	TestCausalConvDilated();
	TestGatedDelta();
	{
		const uint64_t rng_saved = rng_state;
		TestGatedDeltaTree();
		TestSsmScanAndNormGate();
		TestPosHeadScaleAndLayerNorm();
		TestAffineNorm();
		rng_state = rng_saved;
	}
	TestChannelDelta();
	TestAttention(1u,1u,0u);
	TestAttention(1000u,1u,0u);
	TestAttention(8192u,4u,0u);
	TestAttention(300u,40u,1u);
	TestAttention(2048u,64u,1u);
	TestAttention(2048u,256u,1u);
	{
		const AttentionCase qwen = att, sliding = { 16u, 8u, 256u, 8192u, 6144u, 1024u, 0u, 1.0f, 0u, 0u, 0u }, full = { 16u, 2u, 512u, 10240u, 9216u, 0u, 0u, 1.0f, 0u, 0u, 0u },
			muse_sliding = { 32u, 2u, 128u, 4608u, 4352u, 2048u, SPARK_ATTENTION_GATE_SIGMOID_BF16, 0.08838834764831845f, 1u, 0u, 0u },
			muse_full = { 32u, 2u, 128u, 4608u, 4352u, 0u, SPARK_ATTENTION_GATE_SIGMOID_BF16, 0.08838834764831845f, 1u, 0u, 0u },
			mimo_sliding = { 16u, 4u, 192u, 512u, 0u, 128u, 0u, 0.07216878364870322f, 0u, 128u, 1u },
			mimo_full = { 16u, 4u, 192u, 512u, 0u, 0u, 0u, 0.07216878364870322f, 0u, 128u, 0u },
			latent = { 8u, 1u, 576u, 512u, 0u, 0u, 0u, 0.07216878364870322f, 0u, 512u, 0u },
			tiny64 = { 16u, 2u, 64u, 1280u, 1152u, 0u, SPARK_ATTENTION_GATE_SIGMOID_BF16, 0.125f, 1u, 0u, 0u },
			mid192 = { 8u, 1u, 192u, 1920u, 1728u, 0u, 0u, 0.07216878364870322f, 0u, 0u, 0u };
		att = sliding;
		TestAttention(2048u,1u,0u);
		TestAttention(2048u,64u,1u);
		att = full;
		TestAttention(1000u,1u,0u);
		TestAttention(300u,40u,1u);
		att = muse_sliding;
		TestAttention(3000u,1u,0u);
		TestAttention(300u,40u,1u);
		att = muse_full;
		TestAttention(1000u,4u,0u);
		TestAttention(2048u,64u,1u);
		att = mimo_sliding;
		TestAttention(1000u,2u,0u);
		TestAttention(300u,40u,1u);
		att = mimo_full;
		TestAttention(1000u,4u,0u);
		TestAttention(300u,40u,1u);
		att = latent;
		TestAttention(1000u,2u,0u);
		TestAttention(300u,40u,1u);
		att = tiny64;
		TestAttention(1000u,2u,0u);
		TestAttention(300u,40u,1u);
		att = mid192;
		TestAttention(1000u,2u,0u);
		TestAttention(300u,40u,1u);
		att = qwen;
	}
	TestAttentionPages();
	{
		const uint64_t rng_saved = rng_state;
		TestAttentionTree();
		TestKvMove();
		rng_state = rng_saved;
	}
	TestGeluMul(2u);
	TestGatedMulRouted(24u,SPARK_GATED_GELU_TANH);
	TestGatedMulRouted(24u,SPARK_GATED_SILU);
	TestGatedMulRouted(24u,SPARK_GATED_SILU_CLAMP);
	TestGatedMulRouted(24u,SPARK_GATED_SILU_GATE_LIMIT);
	TestScaleAndSoftcap();
	TestSampleRows();
	TestRoutes(3u);
	TestRoutesPinned(3u);
	TestRoutesNonFinite();
	TestLinearRouted(2u);
	TestLinearRoutedMxfp4(2u,4096u,512u);
	TestMimoKernels(3u);
	TestHyperKernels(3u);
	TestSharedExpert(3u);
	TestRouteGroups(5u);
	TestRouteWide(3u);
	TestRoutePinned(5u);
	TestNgram(0u);
	TestLinearRoutedNvfp4(2u,2560u,96u);
	TestLinearRoutedNvfp4(2u,640u,160u);
	TestLinearRoutedNvfp4(1u,256u,64u);
	TestLinearRoutedMxfp4(1u,2048u,1024u);
	TestBranchNorms(2u,1u);
	TestBranchNorms(3u,2u);
	TestSiluMul(1u,INFINITY,0u);
	TestSiluMul(10u,INFINITY,0u);
	TestSiluMul(3u,5.0,0u);
	TestSiluMul(3u,7.0,1u);
	TestSituMul(3u,4.0f,25.0f);
	TestSituMul(2u,4.0f,0.0f);
	TestAttnRes(3u,9u);
	TestAttnRes(5u,2u);
	TestAttnRes(2u,1u);
	TestAddRows(1u);
	TestAddRows(9u);
	TestLogprob(1u);
	TestLogprob(3u);
	TestLinearFp8(150u,4096u,1000u,0u,20000u,0u);
	TestHcCombKernels(3u,1u);
	TestHcCombKernels(17u,1u);
	TestNgram(1u);
	TestBlockQdq(SPARK_QDQ_FP8,3u,5120u);
	TestBlockQdq(SPARK_QDQ_FP8,17u,2304u);
	TestBlockQdq(SPARK_QDQ_FP4,5u,512u);
	TestBlockQdq(SPARK_QDQ_FP4_POW2,3u,4096u);
	TestRouteSqrtSoftplus(5u);
	TestStreamKeyGate(3u);
	TestKvCompress(2u);
	TestKvCompress(1u);
	TestCompressedPositions(2u);
	TestCompressedPositions(1u);
	TestAttentionExtra(8u);
	TestAttentionExtra(64u);
	TestIndexerTopk(2048u);
	TestIndexerTopk(512u);
	TestIndexerExpand();
	TestIndexerScore(64u,0u);
	TestIndexerScore(64u,1u);
	TestIndexerScore(4u,2u);
	TestIndexerScore(32u,3u);
	TestIndexerAttention(8u,2u,128u);
	TestIndexerAttention(16u,1u,512u);
	TestIndexerStoreKeys(SPARK_INDEXER_NORM_LAYER,0u,64u);
	TestIndexerStoreKeys(SPARK_INDEXER_NORM_RMS,0u,64u);
	TestIndexerStoreKeys(SPARK_INDEXER_NORM_LAYER,1u,0u);
	TestIndexerStoreKeys(SPARK_INDEXER_NORM_NONE,0u,0u);
	TestIndexerPoolKeys();
	TestIndexerScorePooled();
	TestIndexerScorePooledNorm();
	TestIndexerAttentionExtra(16u);
	TestIndexerCandidates();
	TestPolyNorm(5u,1280u,0u,1u,1e6);
	TestPolyNorm(4u,1000u,1u,1u,3.0);
	TestPolyNorm(9u,1280u,1u,6u,1e6);
	TestDifferentialGate(3u);
	TestHcClamped(3u);
	{
		enum { W_ROWS = 12u, W_DIM = 32u };
		for ( uint32_t ov = 0u; ov < 2u; ov++ )
		{
			const uint32_t coff = ov ? 2u : 1u, R = 4u, st_stride = (ov ? 9u : 3u) * W_DIM;
			SparkDeviceBuffer kvb, scb, apeb, stb, posb, rbb, sib, rmb, poolb;
			float *kv = (float *)Shared(&kvb, W_ROWS * coff * W_DIM * 4u, "wkv");
			float *sc = (float *)Shared(&scb, W_ROWS * coff * W_DIM * 4u, "wsc");
			float *ape = (float *)Shared(&apeb, R * coff * W_DIM * 4u, "wape");
			float *st = (float *)Shared(&stb, 2u * st_stride * 4u, "wst");
			uint32_t *pos = (uint32_t *)Shared(&posb, W_ROWS * 4u, "wpos");
			uint32_t *rb = (uint32_t *)Shared(&rbb, 3u * 4u, "wrb");
			uint32_t *si = (uint32_t *)Shared(&sib, 2u * 4u, "wsi");
			uint32_t *rm = (uint32_t *)Shared(&rmb, W_ROWS * 4u, "wrm");
			uint16_t *pool = (uint16_t *)Shared(&poolb, W_ROWS * W_DIM * 2u, "wpool");
			double ref_kv[W_ROWS * 2u * W_DIM], ref_sc[W_ROWS * 2u * W_DIM], ref_ape[4u * 2u * W_DIM];
			for ( uint32_t i = 0u; i < W_ROWS * coff * W_DIM; i++ ) { kv[i] = (float)(Normal() * 1.5); sc[i] = (float)(Normal() * 0.8); ref_kv[i] = kv[i]; ref_sc[i] = sc[i]; }
			for ( uint32_t i = 0u; i < R * coff * W_DIM; i++ ) { ape[i] = (float)(Normal() * 0.5); ref_ape[i] = ape[i]; }
			for ( uint32_t i = 0u; i < W_ROWS; i++ ) { pos[i] = i; rm[i] = i; }
			memset(st, 0, 2u * st_stride * 4u);
			rb[0] = 0u; rb[1] = 10u; si[0] = 0u;
			SparkOpsSequences seqs = { .row_begin = Whole(&rbb), .state_index = Whole(&sib), .sequences = 1u, .commit = 1u };
			SparkCompressParams cp = { .rows = 10u, .sequences = 1u, .width = W_DIM, .ratio = R, .state_stride = st_stride, .commit = 1u, .overlap = ov };
			Check clean = { 0 }, corrupted = { 0 };
			if ( Run(SparkOpsKvCompressWindow(&ops, queue, Whole(&kvb), Whole(&scb), Whole(&apeb), Whole(&stb), &seqs, Whole(&posb), 0, Whole(&poolb), &cp), "kv_compress_window prefill") )
			{
				rb[0] = 10u; rb[1] = 12u; cp.rows = 12u; cp.commit = 0u;
				if ( Run(SparkOpsKvCompressWindow(&ops, queue, Whole(&kvb), Whole(&scb), Whole(&apeb), Whole(&stb), &seqs, Whole(&posb), 0, Whole(&poolb), &cp), "kv_compress_window verify") )
				{
					SparkTensor rmt = Whole(&rmb);
					cp.commit = 1u;
					(void)Run(SparkOpsKvCompressWindow(&ops, queue, Whole(&kvb), Whole(&scb), Whole(&apeb), Whole(&stb), &seqs, Whole(&posb), &rmt, Whole(&poolb), &cp), "kv_compress_window keep");
					for ( uint32_t blk = 0u; blk < 3u; blk++ )
					{
						const uint32_t row = (blk + 1u) * R - 1u;
						for ( uint32_t c = 0u; c < W_DIM; c++ )
						{
							double sm = -1e30, sum_e = 0.0, num = 0.0;
							for ( uint32_t k = 0u; k < R; k++ )
							{
								const uint32_t r1 = blk * R + k;
								const double s1 = ref_sc[r1 * coff * W_DIM + (ov ? W_DIM : 0u) + c] + ref_ape[k * coff * W_DIM + (ov ? W_DIM : 0u) + c];
								if ( s1 > sm ) sm = s1;
								if ( ov && blk > 0u )
								{
									const uint32_t r0 = (blk - 1u) * R + k;
									const double s0 = ref_sc[r0 * coff * W_DIM + c] + ref_ape[k * coff * W_DIM + c];
									if ( s0 > sm ) sm = s0;
								}
							}
							for ( uint32_t k = 0u; k < R; k++ )
							{
								const uint32_t r1 = blk * R + k;
								const double e1 = exp(ref_sc[r1 * coff * W_DIM + (ov ? W_DIM : 0u) + c] + ref_ape[k * coff * W_DIM + (ov ? W_DIM : 0u) + c] - sm);
								sum_e += e1; num += e1 * ref_kv[r1 * coff * W_DIM + (ov ? W_DIM : 0u) + c];
								if ( ov && blk > 0u )
								{
									const uint32_t r0 = (blk - 1u) * R + k;
									const double e0 = exp(ref_sc[r0 * coff * W_DIM + c] + ref_ape[k * coff * W_DIM + c] - sm);
									sum_e += e0; num += e0 * ref_kv[r0 * coff * W_DIM + c];
								}
							}
							const double expected = num / sum_e;
							Observe(&clean, Bf16(pool[row * W_DIM + c]), expected, fabs(expected) * 2.0 * UNIT_BF16 + 1e-3);
							Observe(&corrupted, Bf16(pool[row * W_DIM + c]) + (c == 0u && blk == 0u ? 4.0 : 0.0), expected, fabs(expected) * 2.0 * UNIT_BF16 + 1e-3);
						}
					}
				}
			}
			Report(ov ? "kv_compress_window_overlap" : "kv_compress_window", "12 rows x 32, ratio 4, prefill+verify+keep", &clean, &corrupted, "online softmax matches float64 reference");
			SparkDeviceFree(&kvb); SparkDeviceFree(&scb); SparkDeviceFree(&apeb); SparkDeviceFree(&stb);
			SparkDeviceFree(&posb); SparkDeviceFree(&rbb); SparkDeviceFree(&sib); SparkDeviceFree(&rmb); SparkDeviceFree(&poolb);
		}
		{
			enum { H_ROWS = 4u, H_DIM = 128u };
			SparkDeviceBuffer hb;
			uint16_t *hd = (uint16_t *)Shared(&hb, H_ROWS * H_DIM * 2u, "hadamard128");
			double orig[H_ROWS * H_DIM];
			for ( uint32_t i = 0u; i < H_ROWS * H_DIM; i++ ) { hd[i] = ToBf16((float)(Normal() * 2.0)); orig[i] = Bf16(hd[i]); }
			Check clean = { 0 }, corrupted = { 0 };
			if ( Run(SparkOpsHadamard128(&ops, queue, Whole(&hb), H_ROWS), "hadamard_128") )
			{
				const double inv = 1.0 / sqrt(128.0);
				for ( uint32_t r = 0u; r < H_ROWS; r++ )
					for ( uint32_t i = 0u; i < H_DIM; i++ )
					{
						double acc = 0.0;
						for ( uint32_t j = 0u; j < H_DIM; j++ )
							acc += (__builtin_parity(i & j) ? -1.0 : 1.0) * orig[r * H_DIM + j];
						const double expected = acc * inv;
						Observe(&clean, Bf16(hd[r * H_DIM + i]), expected, fabs(expected) * 2.0 * UNIT_BF16 + 2e-2);
						Observe(&corrupted, Bf16(hd[r * H_DIM + i]) + (i == 0u && r == 0u ? 3.0 : 0.0), expected, fabs(expected) * 2.0 * UNIT_BF16 + 2e-2);
					}
			}
			Report("hadamard_128", "4 rows x 128", &clean, &corrupted, "FWHT H_128 / sqrt(128) matches float64 Sylvester matrix");
			SparkDeviceFree(&hb);
		}
		{
			const uint32_t N = 64u, K = 128u, count = N * K;
			SparkDeviceBuffer encoded_buf, decoded_buf, x_buf, y_f8c12_buf, y_ref_buf;
			uint16_t *weights = (uint16_t *)malloc((size_t)count * sizeof(uint16_t));
			SparkF8c12Plan plan;
			SparkF8c12Params f8p = {0};
			SparkGemvParams gp = {0};
			uint64_t written = 0u;
			uint32_t i;
			if ( weights != 0 )
			{
				for ( i = 0u; i < count; ++i )
				{
					uint64_t r = NextRandom();
					uint16_t sign = (uint16_t)((r & 1u) << 15);
					uint16_t low = (uint16_t)((r >> 1) & 0xFFu);
					uint16_t pair = (i % 500u) == 0u ? (uint16_t)((r >> 9) & 0x7Fu) : (uint16_t)(56u + ((r >> 9) & 7u));
					weights[i] = (uint16_t)(sign | (uint16_t)(pair << 8) | low);
				}
				if ( SparkF8c12PlanEncode(weights, count, &plan) == SPARK_STATUS_OK )
				{
					uint8_t *enc_host = (uint8_t *)Shared(&encoded_buf, plan.encoded_bytes, "f8c12_enc");
					uint16_t *dec_host = (uint16_t *)Shared(&decoded_buf, (uint64_t)count * sizeof(uint16_t), "f8c12_dec");
					uint16_t *x_host = (uint16_t *)Shared(&x_buf, (uint64_t)K * sizeof(uint16_t), "f8c12_x");
					uint16_t *y1_host = (uint16_t *)Shared(&y_f8c12_buf, (uint64_t)N * sizeof(uint16_t), "f8c12_y");
					uint16_t *y2_host = (uint16_t *)Shared(&y_ref_buf, (uint64_t)N * sizeof(uint16_t), "f8c12_yref");
					for ( i = 0u; i < K; ++i )
						x_host[i] = ToBf16((float)(Normal() * 0.25));
					if ( SparkF8c12Encode(weights, count, enc_host, plan.encoded_bytes, &written) != SPARK_STATUS_OK || written != plan.encoded_bytes )
						failures++;
					f8p.high_base = plan.high_base;
					f8p.element_count = (uint32_t)plan.element_count;
					f8p.escape_count = (uint32_t)plan.escape_count;
					gp.rows = 1u; gp.input_dimension = K; gp.output_dimension = N; gp.input_stride = K; gp.output_stride = N;
					if ( SparkOpsDecodeF8c12(&ops, queue, Whole(&encoded_buf), Whole(&decoded_buf), &f8p) != SPARK_STATUS_OK ||
						SparkDeviceQueueWait(queue,SPARK_DEVICE_WAIT_FOREVER) != SPARK_STATUS_OK ||
						memcmp(weights, dec_host, (size_t)count * sizeof(uint16_t)) != 0 )
						failures++;
					if ( SparkOpsLinearF8c12(&ops, queue, Whole(&x_buf), Whole(&encoded_buf), Whole(&decoded_buf), Whole(&y_f8c12_buf), &f8p, &gp) != SPARK_STATUS_OK ||
						SparkOpsLinear(&ops, queue, Whole(&x_buf), Whole(&decoded_buf), Whole(&y_ref_buf), &gp) != SPARK_STATUS_OK ||
						SparkDeviceQueueWait(queue,SPARK_DEVICE_WAIT_FOREVER) != SPARK_STATUS_OK ||
						memcmp(y1_host, y2_host, (size_t)N * sizeof(uint16_t)) != 0 )
						failures++;
					{
						SparkF8c12StripedPlan splan;
						SparkF8c12StripedParams sp = {0};
						SparkDeviceBuffer senc_buf, sidx_buf, sgat_buf, sgemv_buf;
						uint64_t sw = 0u;
						if ( SparkF8c12StripedPlanEncode(weights, N, K, &splan) == SPARK_STATUS_OK )
						{
							uint8_t *se_host = (uint8_t *)Shared(&senc_buf, splan.encoded_bytes, "f8c12_senc");
							uint32_t *si_host = (uint32_t *)Shared(&sidx_buf, 4u * sizeof(uint32_t), "f8c12_sidx");
							uint16_t *sg_host = (uint16_t *)Shared(&sgat_buf, 4u * (uint64_t)K * sizeof(uint16_t), "f8c12_sgat");
							uint16_t *sy_host = (uint16_t *)Shared(&sgemv_buf, (uint64_t)N * sizeof(uint16_t), "f8c12_sy");
							if ( SparkF8c12StripedEncode(weights, N, K, se_host, splan.encoded_bytes, &sw) != SPARK_STATUS_OK || sw != splan.encoded_bytes )
								failures++;
							si_host[0] = 63u; si_host[1] = 0u; si_host[2] = 17u; si_host[3] = 31u;
							sp.row_count = splan.row_count; sp.row_elements = splan.row_elements;
							sp.row_nibble_bytes = splan.row_nibble_bytes; sp.total_escapes = splan.total_escapes;
							sp.out_rows = 4u;
							if ( SparkOpsGatherF8c12Rows(&ops, queue, Whole(&senc_buf), Whole(&sidx_buf), Whole(&sgat_buf), &sp) != SPARK_STATUS_OK ||
								SparkDeviceQueueWait(queue,SPARK_DEVICE_WAIT_FOREVER) != SPARK_STATUS_OK ||
								memcmp(sg_host + 0u * K, weights + 63u * K, (size_t)K * sizeof(uint16_t)) != 0 ||
								memcmp(sg_host + 2u * K, weights + 17u * K, (size_t)K * sizeof(uint16_t)) != 0 )
								failures++;
							if ( SparkOpsGemvF8c12(&ops, queue, Whole(&senc_buf), Whole(&x_buf), Whole(&sgemv_buf), &sp) != SPARK_STATUS_OK ||
								SparkDeviceQueueWait(queue,SPARK_DEVICE_WAIT_FOREVER) != SPARK_STATUS_OK )
								failures++;
							for ( i = 0u; i < N; ++i )
								if ( fabs((double)Bf16(sy_host[i]) - (double)Bf16(y2_host[i])) > 1e-2 + 1e-2 * fabs((double)Bf16(y2_host[i])) )
									failures++;
							SparkDeviceFree(&sgemv_buf);
							SparkDeviceFree(&sgat_buf);
							SparkDeviceFree(&sidx_buf);
							SparkDeviceFree(&senc_buf);
						}
						else
							failures++;
					}
					SparkDeviceFree(&y_ref_buf);
					SparkDeviceFree(&y_f8c12_buf);
					SparkDeviceFree(&x_buf);
					SparkDeviceFree(&decoded_buf);
					SparkDeviceFree(&encoded_buf);
				}
				else
					failures++;
				free(weights);
			}
			else
				failures++;
		}
	}
	if ( receipt != 0 )
	{
		fputs("\n]\n",receipt);
		fclose(receipt);
	}
	SparkDeviceOpsClose(&ops);
	SparkDeviceQueueDestroy(queue);
	if ( failures != 0 )
	{
		printf("metal kernels: %d failure(s)\n",failures);
		return(1);
	}
	printf("PASS metal kernels: every operation matches its float64 reference and every corrupted input fails\n");
	return(0);
}
