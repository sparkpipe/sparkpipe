#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#include <dirent.h>
#include "sparkpipe/spark_error_site.h"
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>
#include "sparkpipe/spark_sha256.h"
#include "sparkpipe/spark_weightd_attach.h"
#include "weightd_spawn.h"

static int32_t SparkWeightdReadDigest(FILE *file,char digest[SPARK_SHA256_HEX_BYTES])
{
	uint32_t i;
	int32_t tail;
	const size_t hex_chars = SPARK_SHA256_HEX_BYTES - 1u;
	if ( fread(digest,sizeof(digest[0]),hex_chars,file) != hex_chars ) return(-1);
	for (i=0u; i<hex_chars; i++)
		if ( (digest[i] < '0' || digest[i] > '9') && (digest[i] < 'a' || digest[i] > 'f') ) return(-2);
	tail = fgetc(file);
	if ( tail != EOF && tail != ' ' && tail != '\t' && tail != '\n' ) return(-3);
	if ( ferror(file) != 0 ) return(-4);
	digest[hex_chars] = '\0';
	return(0);
}

static int32_t SparkWeightdReadDigestPath(const char *path,char digest[SPARK_SHA256_HEX_BYTES])
{
	struct stat info;
	FILE *file;
	int32_t fd,status;
	fd = open(path,O_RDONLY | O_NONBLOCK);
	if ( fd < 0 ) return(-7);
	if ( fstat(fd,&info) != 0 || S_ISREG(info.st_mode) == 0 ) {
		(void)close(fd);
		return(-20);
	}
	file = fdopen(fd,"rb");
	if ( file == 0 ) {
		(void)close(fd);
		return(-21);
	}
	status = SparkWeightdReadDigest(file,digest);
	(void)fclose(file);
	SPARK_RETURN(status);
}

static int32_t SparkWeightdFindDigest(DIR *directory,const char *root,char digest[SPARK_SHA256_HEX_BYTES])
{
	struct dirent *entry;
	char path[1024];
	uint32_t found = 0u;
	int32_t bytes,status;
	errno = 0;
	for (;;) {
		entry = readdir(directory);
		if ( entry == 0 ) break;
		bytes = (int32_t)strlen(entry->d_name);
		if ( bytes <= 7 || strcmp(entry->d_name + bytes - 7,".sha256") != 0 ) continue;
		if ( found != 0u ) return(-5);
		bytes = snprintf(path,sizeof(path),"%s/packs/%s",root,entry->d_name);
		if ( bytes < 0 || (uint32_t)bytes >= sizeof(path) ) return(-6);
		status = SparkWeightdReadDigestPath(path,digest);
		if ( status != 0 ) SPARK_RETURN(status);
		found = 1u;
		errno = 0;
	}
	if ( errno != 0 ) return(-8);
	return(found != 0u ? 0 : -9);
}

static int32_t SparkWeightdResolveDigest(const char *root,char digest[SPARK_SHA256_HEX_BYTES])
{
	DIR *directory;
	char path[1024];
	int32_t bytes,status;
	bytes = snprintf(path,sizeof(path),"%s/packs",root);
	if ( bytes < 0 || (uint32_t)bytes >= sizeof(path) ) return(-10);
	directory = opendir(path);
	if ( directory == 0 ) return(-11);
	status = SparkWeightdFindDigest(directory,root,digest);
	(void)closedir(directory);
	SPARK_RETURN(status);
}

static int32_t SparkWeightdSockErr(int32_t fd)
{
	int32_t err = 0;
	socklen_t len = (socklen_t)sizeof(err);
	return getsockopt(fd, SOL_SOCKET, SO_ERROR, &err, &len) == 0 ? err : -1;
}

static int32_t SparkWeightdTransient(int32_t err)
{
	if (err == EAGAIN || err == EINPROGRESS)
		return 1;
	return err == EALREADY || err == EINTR;
}

static int32_t SparkWeightdConnect(int32_t fd, const struct sockaddr_un *address)
{
	uint32_t tries;
	for (tries = 0u; tries < 200u; tries++) {
		struct pollfd waiter = { fd, POLLOUT, 0 };
		if (connect(fd, (const struct sockaddr *)address, sizeof(*address)) == 0 || errno == EISCONN)
			return SparkWeightdSockErr(fd) == 0 ? 0 : -16;
		if (!SparkWeightdTransient(errno))
			break;
		if (poll(&waiter, 1u, 10) > 0) {
			int32_t err = SparkWeightdSockErr(fd);
			if (err != 0 && !SparkWeightdTransient(err))
				break;
		}
	}
	return -16;
}

int32_t SparkModelResidentdPrepareWeightd(const char *root,const char *socket_path)
{
	struct sockaddr_un address;
	char digest[SPARK_SHA256_HEX_BYTES];
	int32_t fd,status;
	if ( root == 0 || socket_path == 0 || root[0] == '\0' || socket_path[0] == '\0' ) return(-12);
	if ( strlen(socket_path) >= sizeof(address.sun_path) ) return(-13);
	status = SparkWeightdResolveDigest(root,digest);
	if ( status != 0 ) SPARK_RETURN(status);
	fd = socket(AF_UNIX,SOCK_STREAM,0);
	if ( fd < 0 ) return(-15);
	if ( fcntl(fd,F_SETFL,O_NONBLOCK) != 0 ) {
		(void)close(fd);
		return(-19);
	}
	memset(&address,0,sizeof(address));
	address.sun_family = AF_UNIX;
	memcpy(address.sun_path,socket_path,strlen(socket_path) + 1u);
	status = SparkWeightdConnect(fd,&address);
	(void)close(fd);
	if ( status != 0 ) return(status);
	if ( setenv(SPARK_WEIGHTD_ATTACH_ENV_SOCKET,socket_path,1) != 0 ) return(-17);
	if ( setenv(SPARK_WEIGHTD_ATTACH_ENV_SHA256,digest,1) != 0 ) return(-18);
	return(0);
}
