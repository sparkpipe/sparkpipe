#include "spark_filesystem.h"
#include "sparkpipe/spark_error_site.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#define SPARK_FILE_COPY_BUFFER_BYTES 65536u

static bool SparkPathIsRealDirectory(const char *path)
{
    struct stat status;
    return path && lstat(path, &status) == 0 && S_ISDIR(status.st_mode) && !S_ISLNK(status.st_mode);
}

void SparkSetError(char *error_buffer, uint32_t error_buffer_bytes, const char *format, ...)
{
    va_list arguments;
    if (!error_buffer || !error_buffer_bytes || !format) {
        return;
    }
    va_start(arguments, format);
    vsnprintf(error_buffer, error_buffer_bytes, format, arguments);
    va_end(arguments);
}

SparkStatus SparkReadEntireFile(const char *path, char **data, size_t *data_bytes)
{
    FILE *file;
    int64_t file_bytes;
    char *buffer;
    size_t bytes_read;
    if (!path || !data || !data_bytes) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    *data = 0;
    *data_bytes = 0u;
    file = fopen(path, "rb");
    if (!file) {
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    if (fseek(file, 0, SEEK_END) != 0) {
        fclose(file);
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    file_bytes = (int64_t)ftell(file);
    if (file_bytes < 0 || (uint64_t)file_bytes >= SIZE_MAX || fseek(file, 0, SEEK_SET) != 0) {
        fclose(file);
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    buffer = (char *)malloc((size_t)file_bytes + 1u);
    if (!buffer) {
        fclose(file);
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    }
    bytes_read = fread(buffer, 1u, (size_t)file_bytes, file);
    if (bytes_read != (size_t)file_bytes || ferror(file) != 0) {
        free(buffer);
        fclose(file);
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    if (fclose(file) != 0) {
        free(buffer);
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    buffer[bytes_read] = '\0';
    *data = buffer;
    *data_bytes = bytes_read;
    return SPARK_STATUS_OK;
}


SparkStatus SparkWriteFdAll(int32_t fd, const uint8_t *data, size_t data_bytes)
{
    size_t off = 0u;
    while (off < data_bytes) {
        ssize_t wr = write(fd, data + off, data_bytes - off);
        if (wr < 0) {
            if (errno == EINTR) {
                continue;
            }
            return SPARK_STATUS_IO_ERROR;
        }
        if (wr == 0) {
            return SPARK_STATUS_IO_ERROR;
        }
        off += (size_t)wr;
    }
    return SPARK_STATUS_OK;
}

SparkStatus SparkWriteEntireFile(const char *path, const void *data, size_t data_bytes)
{
    FILE *file;
    size_t bytes_written;
    SparkStatus status;
    if (!path || (!data && data_bytes)) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    file = fopen(path, "wb");
    if (!file) {
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    status = SPARK_STATUS_OK;
    bytes_written = fwrite(data, 1u, data_bytes, file);
    if (bytes_written != data_bytes) {
        status = SPARK_STATUS_IO_ERROR;
    }
    if (fflush(file) != 0) {
        status = SPARK_STATUS_IO_ERROR;
    }
    if (fclose(file) != 0) {
        status = SPARK_STATUS_IO_ERROR;
    }
    return status;
}

SparkStatus SparkWriteEntireFileAtomically(const char *path, const void *data, size_t data_bytes)
{
    static uint64_t SparkAtomicTempSequence;
    char temporary_path[SPARK_INTERNAL_PATH_BYTES];
    SparkStatus status = SPARK_STATUS_OK;
    int32_t descriptor;
    int32_t written;
    uint64_t seq;
    FILE *file;
    if (!path || (!data && data_bytes)) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    seq = __atomic_add_fetch(&SparkAtomicTempSequence, 1u, __ATOMIC_RELAXED);
    written = snprintf(
        temporary_path, sizeof(temporary_path), "%s.tmp.%" PRId64 ".%" PRIu64,
        path, (int64_t)getpid(), seq);
    if (written < 0 || (size_t)written >= sizeof(temporary_path)) {
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    descriptor = open(temporary_path, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    if (descriptor < 0) {
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    file = fdopen(descriptor, "wb");
    if (!file) {
        (void)close(descriptor);
        unlink(temporary_path);
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    if (data_bytes && fwrite(data, 1u, data_bytes, file) != data_bytes) {
        status = SPARK_STATUS_IO_ERROR;
    }
    if (fflush(file) != 0) {
        status = SPARK_STATUS_IO_ERROR;
    }
    if (fclose(file) != 0) {
        status = SPARK_STATUS_IO_ERROR;
    }
    if (status != SPARK_STATUS_OK) {
        unlink(temporary_path);
        return status;
    }
    if (rename(temporary_path, path) != 0) {
        unlink(temporary_path);
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    return SPARK_STATUS_OK;
}

SparkStatus SparkCopyFile(const char *source_path, const char *destination_path)
{
    FILE *source;
    FILE *destination;
    uint8_t buffer[SPARK_FILE_COPY_BUFFER_BYTES];
    SparkStatus status;
    if (!source_path || !destination_path) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    source = fopen(source_path, "rb");
    if (!source) {
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    destination = fopen(destination_path, "wb");
    if (!destination) {
        fclose(source);
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    status = SPARK_STATUS_OK;
    for (;;) {
        size_t bytes_read = fread(buffer, 1u, sizeof(buffer), source);
        if (!bytes_read) {
            break;
        }
        if (fwrite(buffer, 1u, bytes_read, destination) != bytes_read) {
            status = SPARK_STATUS_IO_ERROR;
            break;
        }
    }
    if (ferror(source) != 0 || fflush(destination) != 0) {
        status = SPARK_STATUS_IO_ERROR;
    }
    if (fclose(source) != 0 || fclose(destination) != 0) {
        status = SPARK_STATUS_IO_ERROR;
    }
    if (status != SPARK_STATUS_OK) {
        unlink(destination_path);
    }
    return status;
}

SparkStatus SparkCreateDirectories(const char *path)
{
    char mutable_path[SPARK_INTERNAL_PATH_BYTES];
    size_t path_length;
    size_t character_index;
    if (!path || path[0] == '\0') {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    path_length = strlen(path);
    if (path_length >= sizeof(mutable_path)) {
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    memcpy(mutable_path, path, path_length + 1u);
    for (character_index = 1u; character_index < path_length; ++character_index) {
        if (mutable_path[character_index] != '/') {
            continue;
        }
        mutable_path[character_index] = '\0';
        if (mkdir(mutable_path, 0775) != 0 && errno != EEXIST) {
            SPARK_FAIL(SPARK_STATUS_IO_ERROR);
        }
        if (!SparkPathIsRealDirectory(mutable_path)) {
            SPARK_FAIL(SPARK_STATUS_IO_ERROR);
        }
        mutable_path[character_index] = '/';
    }
    if (mkdir(mutable_path, 0775) != 0 && errno != EEXIST) {
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    return SparkPathIsRealDirectory(mutable_path) ? SPARK_STATUS_OK : SPARK_STATUS_IO_ERROR;
}

bool SparkPathRealDirTree(const char *path)
{
    char mutable_path[SPARK_INTERNAL_PATH_BYTES];
    size_t path_length;
    size_t character_index;
    if (!path || !SparkPathIsNormalized(path, path[0] == '/')) {
        return false;
    }
    path_length = strlen(path);
    if (path_length >= sizeof(mutable_path)) {
        return false;
    }
    memcpy(mutable_path, path, path_length + 1u);
    for (character_index = path[0] == '/' ? 1u : 0u;
         character_index < path_length; ++character_index) {
        if (mutable_path[character_index] != '/') {
            continue;
        }
        mutable_path[character_index] = '\0';
        if (!SparkPathIsRealDirectory(mutable_path)) {
            return false;
        }
        mutable_path[character_index] = '/';
    }
    return SparkPathIsRealDirectory(mutable_path);
}

static bool SparkPathIsProtectedRoot(const char *path)
{
    if (!path || path[0] == '\0') {
        return true;
    }
    return strcmp(path, "/") == 0 || strcmp(path, ".") == 0 || strcmp(path, "..") == 0;
}

static SparkStatus SparkRemoveDirectoryEntries(const char *path)
{
    DIR *directory = opendir(path);
    SparkStatus status = SPARK_STATUS_OK;
    if (!directory) {
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    for (;;) {
        struct dirent *entry;
        char child_path[SPARK_INTERNAL_PATH_BYTES];
        errno = 0;
        entry = readdir(directory);
        if (!entry) {
            break;
        }
        if (strcmp(entry->d_name, ".") == 0 || strcmp(entry->d_name, "..") == 0) {
            continue;
        }
        status = SparkJoinPath(path, entry->d_name, child_path, sizeof(child_path));
        if (status != SPARK_STATUS_OK) {
            break;
        }
        status = SparkRemoveDirectoryTree(child_path);
        if (status != SPARK_STATUS_OK) {
            break;
        }
    }
    if (status == SPARK_STATUS_OK && errno) {
        status = SPARK_STATUS_IO_ERROR;
    }
    if (closedir(directory) != 0 && status == SPARK_STATUS_OK) {
        status = SPARK_STATUS_IO_ERROR;
    }
    return status;
}

SparkStatus SparkRemoveDirectoryTree(const char *path)
{
    struct stat file_status;
    SparkStatus status;
    if (SparkPathIsProtectedRoot(path)) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (lstat(path, &file_status) != 0) {
        return errno == ENOENT ? SPARK_STATUS_OK : SPARK_STATUS_IO_ERROR;
    }
    if (!S_ISDIR(file_status.st_mode)) {
        return unlink(path) == 0 ? SPARK_STATUS_OK : SPARK_STATUS_IO_ERROR;
    }
    status = SparkRemoveDirectoryEntries(path);
    if (status != SPARK_STATUS_OK) {
        return status;
    }
    return rmdir(path) == 0 ? SPARK_STATUS_OK : SPARK_STATUS_IO_ERROR;
}

SparkStatus SparkJoinPath(const char *left, const char *right, char *path, uint32_t path_bytes)
{
    int32_t formatted_bytes;
    const char *separator;
    if (!left || !right || !path || !path_bytes) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    separator = left[0] != '\0' && left[strlen(left) - 1u] == '/' ? "" : "/";
    formatted_bytes = snprintf(path, path_bytes, "%s%s%s", left, separator, right);
    if (formatted_bytes < 0 || (uint32_t)formatted_bytes >= path_bytes) {
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    return SPARK_STATUS_OK;
}

static bool SparkSegmentIsInvalid(const char *segment, uint32_t length)
{
    if (!length) {
        return true;
    }
    if (length == 1u && segment[0] == '.') {
        return true;
    }
    return length == 2u && segment[0] == '.' && segment[1] == '.';
}

static bool SparkAdvanceSegment(const char **cursor_io)
{
    const char *cursor = *cursor_io;
    uint32_t length = 0u;
    while (cursor[length] != '\0' && cursor[length] != '/') {
        ++length;
    }
    if (SparkSegmentIsInvalid(cursor, length)) {
        return false;
    }
    cursor += length;
    if (cursor[0] == '/') {
        ++cursor;
        if (cursor[0] == '\0') {
            return false;
        }
    }
    *cursor_io = cursor;
    return true;
}

bool SparkPathIsNormalized(const char *path, bool absolute)
{
    const char *cursor;
    if (!path || path[0] == '\0' || ((path[0] == '/') != absolute)) {
        return false;
    }
    cursor = path + (absolute ? 1 : 0);
    if (absolute && cursor[0] == '\0') {
        return true;
    }
    while (cursor[0] != '\0') {
        if (!SparkAdvanceSegment(&cursor)) {
            return false;
        }
    }
    return true;
}

SparkStatus SparkResolveRuntimePath(
    const char *runtime_root,
    const char *relative_path,
    char *path,
    uint32_t path_bytes)
{
    if (!SparkPathIsNormalized(runtime_root, true) || !SparkPathIsNormalized(relative_path, false)) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    return SparkJoinPath(runtime_root, relative_path, path, path_bytes);
}

bool SparkPathExists(const char *path)
{
    struct stat file_status;
    return path && stat(path, &file_status) == 0;
}

SparkStatus SparkRunProcess(const char *executable, char *const arguments[], int32_t *exit_code)
{
    pid_t child_process;
    int32_t wait_status;
    if (!executable || !arguments || !exit_code) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    *exit_code = -1;
    child_process = fork();
    if (child_process < 0) {
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    if (!child_process) {
        execvp(executable, arguments);
        _exit(127);
    }
    {
        pid_t waited;
        do {
            waited = waitpid(child_process, &wait_status, 0);
        } while (waited < 0 && errno == EINTR);
        if (waited < 0) {
            SPARK_FAIL(SPARK_STATUS_IO_ERROR);
        }
    }
    if (WIFEXITED(wait_status)) {
        *exit_code = WEXITSTATUS(wait_status);
    } else if (WIFSIGNALED(wait_status)) {
        *exit_code = 128 + WTERMSIG(wait_status);
    } else {
        *exit_code = 255;
    }
    return SPARK_STATUS_OK;
}

SparkStatus SparkCopyString(char *destination, uint32_t destination_bytes, const char *source)
{
    size_t source_bytes;
    if (!destination || !destination_bytes || !source) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    source_bytes = strlen(source);
    if (source_bytes >= destination_bytes) {
        destination[0] = '\0';
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    memcpy(destination, source, source_bytes + 1u);
    return SPARK_STATUS_OK;
}

static bool SparkIsIdentifierStart(char ch)
{
    if (ch >= 'A' && ch <= 'Z') {
        return true;
    }
    if (ch >= 'a' && ch <= 'z') {
        return true;
    }
    return ch == '_';
}

static bool SparkIsIdentifierChar(char ch)
{
    if (SparkIsIdentifierStart(ch)) {
        return true;
    }
    return ch >= '0' && ch <= '9';
}

bool SparkCIdentifierIsValid(const char *identifier, bool allow_empty)
{
    size_t character_index;
    if (!identifier) {
        return false;
    }
    if (identifier[0] == '\0') {
        return allow_empty;
    }
    if (!SparkIsIdentifierStart(identifier[0])) {
        return false;
    }
    for (character_index = 1u; identifier[character_index] != '\0'; ++character_index) {
        if (!SparkIsIdentifierChar(identifier[character_index])) {
            return false;
        }
    }
    return true;
}
