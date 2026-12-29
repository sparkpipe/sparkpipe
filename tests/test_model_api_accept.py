#!/usr/bin/env python3
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
HARNESS = r'''
#include <assert.h>
#define main SparkModelApiMain
#include "node/model_api.c"
#undef main
#include <arpa/inet.h>
#include <sys/time.h>

static volatile int Accepted = -2;

static void *TestAcceptThread(void *argument)
{
	Accepted = api_accept((int)(intptr_t)argument);
	return(0);
}

static double TestCpuSeconds(void)
{
	struct rusage usage;
	assert(getrusage(RUSAGE_SELF,&usage) == 0);
	return((double)usage.ru_utime.tv_sec + (double)usage.ru_utime.tv_usec / 1e6 + (double)usage.ru_stime.tv_sec + (double)usage.ru_stime.tv_usec / 1e6);
}


static void TestSd09AndSd10(void)
{
	struct sockaddr_in addr;
	socklen_t alen = sizeof(addr);
	int srv, cli[API_MAX_CONNECTIONS], i;
	char rbuf[256];
	uint32_t base_t[1000], tail_t[700];
	char utf_buf[3003];
	ApiPromptInput p1, p2;
	ApiOptions opt;
	ApiTokPrefixBase pbase = {0, 0u, 0u, -1};

	setenv("SPARKPIPE_API_IO_TIMEOUT_MS", "120", 1);
	srv = socket(AF_INET, SOCK_STREAM, 0);
	assert(srv >= 0);
	memset(&addr, 0, sizeof(addr));
	addr.sin_family = AF_INET;
	addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
	assert(bind(srv, (struct sockaddr *)&addr, sizeof(addr)) == 0 && listen(srv, SOMAXCONN) == 0);
	assert(getsockname(srv, (struct sockaddr *)&addr, &alen) == 0);
	for (i = 0; i < (int)API_MAX_CONNECTIONS; i++) {
		pthread_t th;
		int cfd;
		cli[i] = socket(AF_INET, SOCK_STREAM, 0);
		assert(cli[i] >= 0 && connect(cli[i], (struct sockaddr *)&addr, sizeof(addr)) == 0);
		if ((i & 1) != 0)
			assert(write(cli[i], "GET /health HTTP/1.1\r\n", 22) == 22);
		cfd = api_accept(srv);
		assert(cfd >= 0);
		(void)__atomic_add_fetch(&ApiActiveConnections, 1u, __ATOMIC_ACQ_REL);
		assert(pthread_create(&th, 0, api_connection, (void *)(intptr_t)cfd) == 0);
		pthread_detach(th);
	}
	for (i = 0; i < (int)API_MAX_CONNECTIONS; i++) {
		ssize_t n = read(cli[i], rbuf, sizeof(rbuf) - 1u);
		assert(n > 0);
		rbuf[n] = '\0';
		assert(strstr(rbuf, "HTTP/1.1 408") != 0);
		close(cli[i]);
	}
	for (i = 0; i < 100 && __atomic_load_n(&ApiActiveConnections, __ATOMIC_ACQUIRE) != 0u; i++) {
		struct timespec nap = {0, 10000000L};
		nanosleep(&nap, 0);
	}
	assert(__atomic_load_n(&ApiActiveConnections, __ATOMIC_ACQUIRE) == 0u);
	{
		pthread_t th;
		int ok_cli = socket(AF_INET, SOCK_STREAM, 0), cfd;
		ssize_t n;
		assert(ok_cli >= 0 && connect(ok_cli, (struct sockaddr *)&addr, sizeof(addr)) == 0);
		cfd = api_accept(srv);
		(void)__atomic_add_fetch(&ApiActiveConnections, 1u, __ATOMIC_ACQ_REL);
		assert(pthread_create(&th, 0, api_connection, (void *)(intptr_t)cfd) == 0);
		assert(write(ok_cli, "GET /health/live HTTP/1.1\r\nHost: localhost\r\n\r\n", 46) == 46);
		n = read(ok_cli, rbuf, sizeof(rbuf) - 1u);
		assert(n > 0);
		rbuf[n] = '\0';
		assert(strstr(rbuf, "HTTP/1.1 200 OK") != 0);
		close(ok_cli);
		assert(pthread_join(th, 0) == 0);
	}
	close(srv);

	for (i = 0; i < 1000; i++)
		base_t[i] = 10000u + (uint32_t)i;
	for (i = 0; i < 420; i++)
		tail_t[i] = base_t[580 + i];
	for (i = 420; i < 700; i++)
		tail_t[i] = 90000u + (uint32_t)i;
	assert(api_tok_unique_overlap(base_t, 1000u, tail_t, 700u) == 420u);
	memcpy(base_t + 980, base_t + 580, 20u * sizeof(uint32_t));
	memcpy(tail_t, base_t + 580, 420u * sizeof(uint32_t));
	assert(api_tok_unique_overlap(base_t, 1000u, tail_t, 700u) == 0u);

	for (i = 0; i < 1000; i++)
		memcpy(utf_buf + 3 * i, "\xe2\x96\x81", 3u);
	utf_buf[3000] = '\0';
	assert(((uint8_t)utf_buf[api_tok_find_splice_back(utf_buf, 2501u)] & 0xc0u) != 0x80u);

	memset(&p1, 0, sizeof(p1));
	memset(&opt, 0, sizeof(opt));
	p1.text = utf_buf;
	p1.bytes = 2400u;
	p1.chat = 1u;
	p1.suffix_off = 2380u;
	api_tok_slot_store_alloc(&p1, base_t, 400u, &opt);
	p2 = p1;
	p2.prompt = 0;
	p2.chat = 2u;
	assert(api_tok_exact_hit_alloc(0u, api_fnv1a64(p2.text, p2.bytes), 0u, &p2, &opt) == 0);
	p2.bytes = 2700u;
	api_tok_prefix_cand_pool(0u, &p2, &pbase);
	assert(pbase.toks == 0);
}

int main(void)
{
	struct rlimit limit,low;
	struct sockaddr_in address;
	socklen_t length = sizeof(address);
	int server,client,fillers[256],filled = 0,index;
	uint64_t raised;
	pthread_t thread;
	double cpu_before,cpu_after;
	struct timespec wait = {0,300000000L},tick = {0,10000000L};
	assert(getrlimit(RLIMIT_NOFILE,&limit) == 0);
	low = limit;
	low.rlim_cur = 64u;
	assert(setrlimit(RLIMIT_NOFILE,&low) == 0);
	raised = api_raise_open_files();
	assert(raised > 64u);
	assert(limit.rlim_max == RLIM_INFINITY || raised == (uint64_t)limit.rlim_max);
	fprintf(stdout,"raised %llu\n",(unsigned long long)raised);

	server = socket(AF_INET,SOCK_STREAM,0);
	memset(&address,0,sizeof(address));
	address.sin_family = AF_INET;
	address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
	assert(bind(server,(struct sockaddr *)&address,sizeof(address)) == 0 && listen(server,SOMAXCONN) == 0);
	assert(getsockname(server,(struct sockaddr *)&address,&length) == 0);
	client = socket(AF_INET,SOCK_STREAM,0);
	assert(connect(client,(struct sockaddr *)&address,sizeof(address)) == 0);
	low.rlim_cur = 48u;
	assert(setrlimit(RLIMIT_NOFILE,&low) == 0);
	for (;;)
	{
		int fd = open("/dev/null",O_RDONLY);
		if ( fd < 0 )
		{
			assert(errno == EMFILE);
			break;
		}
		assert(filled < 256);
		fillers[filled++] = fd;
	}
	cpu_before = TestCpuSeconds();
	assert(pthread_create(&thread,0,TestAcceptThread,(void *)(intptr_t)server) == 0);
	nanosleep(&wait,0);
	cpu_after = TestCpuSeconds();
	assert(Accepted == -2);
	fprintf(stdout,"starved cpu %.3f s over 0.300 s\n",cpu_after - cpu_before);
	assert(cpu_after - cpu_before < 0.1);
	for (index=0; index<4 && filled > 0; index++)
		close(fillers[--filled]);
	for (index=0; index<20 && Accepted == -2; index++)
		nanosleep(&tick,0);
	if ( Accepted == -2 )
	{
		close(client);
		client = socket(AF_INET,SOCK_STREAM,0);
		assert(client >= 0 && connect(client,(struct sockaddr *)&address,sizeof(address)) == 0);
	}
	for (index=0; index<100 && Accepted == -2; index++)
		nanosleep(&tick,0);
	assert(Accepted >= 0);
	assert(pthread_join(thread,0) == 0);
	{
		struct timeval tv_r = {0, 0}, tv_s = {0, 0};
		socklen_t tl = sizeof(tv_r);
		assert(getsockopt(Accepted, SOL_SOCKET, SO_RCVTIMEO, &tv_r, &tl) == 0 && tv_r.tv_sec == API_IO_TIMEOUT_SECONDS);
		assert(getsockopt(Accepted, SOL_SOCKET, SO_SNDTIMEO, &tv_s, &tl) == 0 && tv_s.tv_sec == API_IO_TIMEOUT_SECONDS);
	}
	assert(write(client,"x",1) == 1);
	{
		char byte = 0;
		assert(read(Accepted,&byte,1) == 1 && byte == 'x');
	}
	fprintf(stdout,"accepted after fds freed\n");
	while (filled > 0) close(fillers[--filled]);
	close(Accepted);
	close(client);
	close(server);
	(void)api_raise_open_files();
	TestSd09AndSd10();
	return(0);
}
'''


def main():
    with tempfile.TemporaryDirectory(prefix="api-accept-") as directory:
        source = Path(directory) / "probe.c"
        binary = Path(directory) / "probe"
        source.write_text(HARNESS)
        subprocess.run([
            "cc", "-std=c11", "-O1", "-g", "-Wall", "-Wextra", "-Werror", "-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-D_GNU_SOURCE", "-pthread",
            "-DSPARK_BUILD_COMMIT=\"test\"", "-DSPARK_BUILD_BACKEND=\"test\"", "-DSPARK_BUILD_KERNEL_PROVIDER=\"skl2\"",
            "-I.", "-Iinclude", "-Isrc", "-Imodel-families/common/include",
            str(source), "build/libsparkpipe_runtime.a",
            "build/libsparkpipe_model_common.a", "build/libsparkpipe_core.a",
            "-ldl", "-lpthread", "-o", str(binary),
        ], cwd=ROOT, check=True)
        result = subprocess.run([str(binary)], cwd=ROOT, timeout=40, capture_output=True, text=True)
        if result.returncode:
            sys.stderr.write(result.stdout + result.stderr)
            result.check_returncode()
        assert "accept failed: " in result.stderr and result.stderr.count("accept failed: ") == 1, result.stderr
        assert "accept recovered after " in result.stderr, result.stderr
    print("PASS the API raises its open-files limit to the hard limit, and an accept starved of descriptors waits without spinning, logs once and serves the connection once descriptors free up")


if __name__ == "__main__":
    main()
