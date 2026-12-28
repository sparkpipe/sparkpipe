#include "driver_compiler_manifest.h"

typedef struct SparkCompileReqView {
    const char *model_description_path, *stage_name, *module_library_root;
    const char *output_directory, *compiler_path, *sparkpipe_include_directory;
    const char *const *extra_args;
    uint32_t extra_arg_count;
    bool require_stage;
} SparkCompileReqView;

static SparkStatus SparkRemoveOutputFile(const char *path, SparkErrBuf err)
{
    if (unlink(path) == 0 || errno == ENOENT) {
        return SPARK_STATUS_OK;
    }
    SparkSetError(err.buf, err.cap, "cannot invalidate previous driver output '%s'", path);
    SPARK_FAIL(SPARK_STATUS_IO_ERROR);
}

static SparkStatus SparkInvalidateDriverOutput(const char *output_dir,
    const SparkDriverCompileReport *report, SparkErrBuf err)
{
    SparkStatus st = SparkRemoveOutputFile(report->driver_path, err);
    if (st != SPARK_STATUS_OK) {
        return st;
    }
    st = SparkRemoveOutputFile(report->manifest_path, err);
    if (st != SPARK_STATUS_OK) {
        return st;
    }
    st = SparkRemoveOutputFile(report->generated_source_path, err);
    if (st != SPARK_STATUS_OK) {
        return st;
    }
    char link_dir[SPARK_DRIVER_COMPILER_PATH_BYTES];
    st = SparkJoinPath(output_dir, SPARK_DRIVER_LINK_UNIT_DIRECTORY_NAME, link_dir, sizeof(link_dir));
    if (st != SPARK_STATUS_OK || !SparkPathExists(link_dir)) {
        return st;
    }
    return SparkClearLinkUnitDir(link_dir, err);
}

static SparkStatus SparkValidateExtraArgs(const char *const *args, uint32_t count, SparkErrBuf err)
{
    if (count != 0u && args == 0) {
        SparkSetError(err.buf, err.cap, "driver compiler arguments are missing");
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    for (uint32_t i = 0u; i < count; ++i) {
        if (args[i] == 0) {
            SparkSetError(err.buf, err.cap, "driver compiler argument %u is null", i);
            SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
        }
    }
    return SPARK_STATUS_OK;
}

static bool SparkHasNullReqField(const SparkCompileReqView *v)
{
    bool miss_core = v->model_description_path == 0 || v->module_library_root == 0 || v->output_directory == 0;
    bool miss_tool = v->compiler_path == 0 || v->sparkpipe_include_directory == 0;
    bool miss_stage = v->require_stage && v->stage_name == 0;
    return miss_core || miss_tool || miss_stage;
}

static bool SparkHasEmptyReqField(const SparkCompileReqView *v)
{
    bool emp_core = v->model_description_path[0] == '\0' || v->module_library_root[0] == '\0';
    bool emp_out = v->output_directory[0] == '\0' || v->compiler_path[0] == '\0';
    bool emp_inc = v->sparkpipe_include_directory[0] == '\0' || (v->require_stage && v->stage_name[0] == '\0');
    return emp_core || emp_out || emp_inc;
}

static SparkStatus SparkValidateCompileFields(const SparkCompileReqView *view, const char *empty_msg, SparkErrBuf err)
{
    if (SparkHasNullReqField(view)) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (SparkHasEmptyReqField(view)) {
        SparkSetError(err.buf, err.cap, "%s", empty_msg);
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    return SparkValidateExtraArgs(view->extra_args, view->extra_arg_count, err);
}

static SparkStatus SparkValidateDriverReq(const SparkDriverCompileRequest *req, SparkErrBuf err)
{
    if (req == 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    SparkCompileReqView view = {
        req->model_description_path, req->stage_name, req->module_library_root,
        req->output_directory, req->compiler_path, req->sparkpipe_include_directory,
        req->extra_compiler_arguments, req->extra_compiler_argument_count, true
    };
    return SparkValidateCompileFields(&view, "driver compile request contains an empty required field", err);
}

static SparkStatus SparkValidatePackageReq(const SparkModelPackageCompileRequest *req, SparkErrBuf err)
{
    if (req == 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    SparkCompileReqView view = {
        req->model_description_path, 0, req->module_library_root,
        req->output_directory, req->compiler_path, req->sparkpipe_include_directory,
        req->extra_compiler_arguments, req->extra_compiler_argument_count, false
    };
    return SparkValidateCompileFields(&view, "model package compile request contains an empty required field", err);
}

static SparkStatus SparkPrepareDriverOutput(const char *output_dir, SparkDriverCompileReport *rep, SparkErrBuf err)
{
    SparkStatus st = SparkCreateDirectories(output_dir);
    if (st != SPARK_STATUS_OK) {
        SparkSetError(err.buf, err.cap, "cannot create driver output directory '%s'", output_dir);
        return st;
    }
    bool ok_src = SparkJoinPath(output_dir, SPARK_DRIVER_GENERATED_SOURCE_NAME,
        rep->generated_source_path, sizeof(rep->generated_source_path)) == SPARK_STATUS_OK;
    bool ok_drv = SparkJoinPath(output_dir, SPARK_DRIVER_SHARED_OBJECT_NAME,
        rep->driver_path, sizeof(rep->driver_path)) == SPARK_STATUS_OK;
    bool ok_man = SparkJoinPath(output_dir, SPARK_DRIVER_MANIFEST_NAME,
        rep->manifest_path, sizeof(rep->manifest_path)) == SPARK_STATUS_OK;
    if (!ok_src || !ok_drv || !ok_man) {
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    return SparkInvalidateDriverOutput(output_dir, rep, err);
}

typedef struct SparkStageBuildJob {
    const SparkDriverCompileRequest *request;
    const SparkModelDescription *description;
    const SparkModelStageDescription *stage;
    bool write_manifest;
} SparkStageBuildJob;

static SparkStatus SparkExecuteStagePipeline(const SparkStageBuildJob *job,
    SparkDriverBuildImage *image, SparkDriverCompileReport *report, SparkErrBuf err)
{
    SparkStatus st = SparkPrepareDriverOutput(job->request->output_directory, report, err);
    if (st != SPARK_STATUS_OK) {
        return st;
    }
    st = SparkResolveBuildImage(job->stage, job->request, image, err);
    if (st != SPARK_STATUS_OK) {
        return st;
    }
    st = SparkComputeProgramHash(job->request, job->description, image);
    if (st != SPARK_STATUS_OK) {
        return st;
    }
    st = SparkGenerateDriverSource(report->generated_source_path, job->description, image, err);
    if (st != SPARK_STATUS_OK) {
        return st;
    }
    st = SparkCollectLinkUnits(image, job->request->output_directory, err);
    if (st != SPARK_STATUS_OK) {
        return st;
    }
    st = SparkLinkGeneratedDriver(job->request, image, report, err);
    if (st != SPARK_STATUS_OK) {
        return st;
    }
    st = SparkSha256File(report->driver_path, report->driver_sha256);
    if (st != SPARK_STATUS_OK) {
        SparkSetError(err.buf, err.cap, "cannot hash compiled driver '%s'", report->driver_path);
        return st;
    }
    if (job->write_manifest) {
        st = SparkWriteCompiledManifest(report, job->description, image, err);
        if (st != SPARK_STATUS_OK) {
            return st;
        }
    }
    report->program_count = job->stage->program_count;
    report->operation_count = image->operation_count;
    report->unique_link_unit_count = image->unique_link_unit_count;
    memcpy(report->model_description_sha256, job->description->source_sha256, sizeof(report->model_description_sha256));
    memcpy(report->compiled_program_sha256, image->compiled_program_sha256, sizeof(report->compiled_program_sha256));
    return SPARK_STATUS_OK;
}

static SparkStatus SparkBuildLoadedStage(const SparkStageBuildJob *job,
    SparkDriverBuildImage *image, SparkDriverCompileReport *report, SparkErrBuf err)
{
    memset(report, 0, sizeof(*report));
    SparkDriverImageReset(image);
    SparkStatus st = SparkExecuteStagePipeline(job, image, report, err);
    if (st != SPARK_STATUS_OK) {
        spark_build_image_destroy(image);
        if (report->driver_path[0] != '\0') {
            char clean_buf[256];
            clean_buf[0] = '\0';
            SparkErrBuf clean_err = { clean_buf, (uint32_t)sizeof(clean_buf) };
            SparkStatus clean_st = SparkInvalidateDriverOutput(job->request->output_directory, report, clean_err);
            if (clean_st != SPARK_STATUS_OK) {
                SparkSetError(err.buf, err.cap,
                    "driver compilation failed and stale output cleanup also failed: %s", clean_buf);
                st = clean_st;
            }
        }
    }
    return st;
}

SparkStatus SparkCompileModelDriver(const SparkDriverCompileRequest *request,
    SparkDriverCompileReport *report, char *error_buffer, uint32_t error_buffer_bytes)
{
    if (report == 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    memset(report, 0, sizeof(*report));
    if (error_buffer != 0 && error_buffer_bytes != 0u) {
        error_buffer[0] = '\0';
    }
    SparkErrBuf err = { error_buffer, error_buffer_bytes };
    SparkStatus st = SparkValidateDriverReq(request, err);
    if (st != SPARK_STATUS_OK) {
        return st;
    }
    SparkModelDescription desc;
    SparkModelDescriptionReset(&desc);
    st = SparkLoadModelDescription(request->model_description_path, &desc, err.buf, err.cap);
    if (st != SPARK_STATUS_OK) {
        return st;
    }
    const SparkModelStageDescription *stage = SparkFindModelStage(&desc, request->stage_name);
    if (stage == 0) {
        SparkSetError(err.buf, err.cap, "model description does not contain stage '%s'", request->stage_name);
        SparkModelDescriptionDestroy(&desc);
        SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
    }
    SparkDriverBuildImage image;
    SparkDriverImageReset(&image);
    SparkStageBuildJob job = { request, &desc, stage, true };
    st = SparkBuildLoadedStage(&job, &image, report, err);
    spark_build_image_destroy(&image);
    SparkModelDescriptionDestroy(&desc);
    return st;
}

static SparkStatus SparkAddPkgCount(uint32_t cur, uint32_t add, uint32_t *out)
{
    if (UINT32_MAX - cur < add) {
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    *out = cur + add;
    return SPARK_STATUS_OK;
}

static SparkStatus SparkCompilePkgStageAt(const SparkModelPackageCompileRequest *request,
    const SparkModelDescription *desc, const char *stages_dir, uint32_t idx, SparkPackageWorkspace *ws)
{
    char stage_dir_name[32];
    char stage_out_dir[SPARK_DRIVER_COMPILER_PATH_BYTES];
    int32_t nw = (int32_t)snprintf(stage_dir_name, sizeof(stage_dir_name), "stage_%03u", idx);
    if (nw < 0 || (size_t)nw >= sizeof(stage_dir_name) ||
        SparkJoinPath(stages_dir, stage_dir_name, stage_out_dir, sizeof(stage_out_dir)) != SPARK_STATUS_OK) {
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    SparkDriverCompileRequest stage_req = {
        request->model_description_path, desc->stages[idx].name, request->module_library_root,
        stage_out_dir, request->compiler_path, request->sparkpipe_include_directory,
        request->extra_compiler_arguments, request->extra_compiler_argument_count
    };
    SparkErrBuf silent = { 0, 0u };
    SparkStageBuildJob job = { &stage_req, desc, &desc->stages[idx], false };
    return SparkBuildLoadedStage(&job, &ws->stage_images[idx], &ws->stage_reports[idx], silent);
}

static SparkStatus SparkCompilePkgStages(const SparkModelPackageCompileRequest *request,
    const SparkModelDescription *desc, const char *stages_dir, SparkPackageWorkspace *ws,
    SparkModelPackageCompileReport *report)
{
    report->stage_count = desc->stage_count;
    for (uint32_t i = 0u; i < desc->stage_count; ++i) {
        SparkStatus st = SparkCompilePkgStageAt(request, desc, stages_dir, i, ws);
        if (st != SPARK_STATUS_OK) {
            return st;
        }
        const SparkDriverCompileReport *sr = &ws->stage_reports[i];
        if (SparkAddPkgCount(report->total_program_count, sr->program_count,
                &report->total_program_count) != SPARK_STATUS_OK ||
            SparkAddPkgCount(report->total_operation_count, sr->operation_count,
                &report->total_operation_count) != SPARK_STATUS_OK ||
            SparkAddPkgCount(report->total_collected_link_unit_count, sr->unique_link_unit_count,
                &report->total_collected_link_unit_count) != SPARK_STATUS_OK) {
            SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
        }
    }
    return SPARK_STATUS_OK;
}

static SparkStatus SparkExecutePkgPipeline(const SparkModelPackageCompileRequest *request,
    const char *stages_dir, SparkModelDescription *desc, SparkPackageWorkspace *ws,
    SparkModelPackageCompileReport *report)
{
    SparkErrBuf no_err = { 0, 0u };
    SparkStatus st = SparkCreateDirectories(stages_dir);
    if (st != SPARK_STATUS_OK) {
        return st;
    }
    st = spark_pkg_workspace_create(desc->stage_count, ws);
    if (st != SPARK_STATUS_OK) {
        return st;
    }
    st = SparkCompilePkgStages(request, desc, stages_dir, ws, report);
    if (st != SPARK_STATUS_OK) {
        return st;
    }
    memcpy(report->model_description_sha256, desc->source_sha256, sizeof(report->model_description_sha256));
    st = SparkWritePackageManifest(request->model_description_path, desc, ws, report, no_err);
    if (st != SPARK_STATUS_OK) {
        return st;
    }
    return SparkSha256File(report->package_manifest_path, report->package_manifest_sha256);
}

SparkStatus SparkCompileModelPackage(const SparkModelPackageCompileRequest *request,
    SparkModelPackageCompileReport *report, char *error_buffer, uint32_t error_buffer_bytes)
{
    if (report == 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    memset(report, 0, sizeof(*report));
    if (error_buffer != 0 && error_buffer_bytes != 0u) {
        error_buffer[0] = '\0';
    }
    SparkErrBuf err = { error_buffer, error_buffer_bytes };
    SparkStatus st = SparkValidatePackageReq(request, err);
    if (st != SPARK_STATUS_OK) {
        return st;
    }
    st = SparkCreateDirectories(request->output_directory);
    if (st != SPARK_STATUS_OK) {
        SparkSetError(err.buf, err.cap, "cannot create model package output directory '%s'", request->output_directory);
        return st;
    }
    char stages_dir[SPARK_DRIVER_COMPILER_PATH_BYTES];
    if (SparkJoinPath(request->output_directory, SPARK_MODEL_PACKAGE_MANIFEST_NAME,
            report->package_manifest_path, sizeof(report->package_manifest_path)) != SPARK_STATUS_OK ||
        SparkJoinPath(request->output_directory, SPARK_MODEL_PACKAGE_STAGE_DIRECTORY_NAME,
            stages_dir, sizeof(stages_dir)) != SPARK_STATUS_OK) {
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    st = SparkRemoveOutputFile(report->package_manifest_path, err);
    if (st != SPARK_STATUS_OK) {
        return st;
    }
    st = SparkRemoveDirectoryTree(stages_dir);
    if (st != SPARK_STATUS_OK) {
        SparkSetError(err.buf, err.cap, "cannot clear previous model package stages '%s'", stages_dir);
        return st;
    }
    SparkModelDescription desc;
    SparkModelDescriptionReset(&desc);
    SparkPackageWorkspace ws;
    memset(&ws, 0, sizeof(ws));
    st = SparkLoadModelDescription(request->model_description_path, &desc, err.buf, err.cap);
    if (st == SPARK_STATUS_OK) {
        st = SparkExecutePkgPipeline(request, stages_dir, &desc, &ws, report);
        if (st != SPARK_STATUS_OK && err.buf != 0 && err.cap != 0u && err.buf[0] == '\0') {
            SparkSetError(err.buf, err.cap, "cannot build model package '%s'", request->output_directory);
        }
    }
    spark_pkg_workspace_destroy(&ws);
    SparkModelDescriptionDestroy(&desc);
    if (st != SPARK_STATUS_OK) {
        SparkErrBuf ignore = { 0, 0u };
        SparkRemoveOutputFile(report->package_manifest_path, ignore);
        SparkRemoveDirectoryTree(stages_dir);
    }
    return st;
}
