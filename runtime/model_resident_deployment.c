#include "sparkpipe/spark_model_resident_deployment.h"
#include "sparkpipe/spark_error_site.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "spark_filesystem.h"
#include "sparkpipe/spark_json.h"
#include "sparkpipe/spark_sha256.h"

static const char *const SparkModelResidentDeploymentRootMembers[] =
{
	"schema_version","coordinator_rank_index","adapter","driver","transport",
	"runtime_limits","nodes","tokenizer","weightd","eos_token_ids",
	"chat_template","draft_server","request_inflight_budget_ms"
};
#define SPARK_MODEL_RESIDENT_DEPLOYMENT_ROOT_REQUIRED_MEMBER_COUNT 7u
#define SPARK_MODEL_RESIDENT_DEPLOYMENT_MAX_OBJECT_MEMBER_COUNT 16u
static const char *const SparkModelResidentDeploymentTokenizerMembers[] =
{
	"path", "vocabulary_size", "sha256"
};
static const char *const SparkModelResidentDeploymentChatTemplateMembers[] =
{
	"prefix","thinking_prefix","system","system_thinking","user","observation",
	"assistant","assistant_thinking","turn_suffix","generation",
	"generation_thinking","stop_markers","assistant_suffix","control_markers",
	"plain_prefix","system_suffix","system_suffix_thinking","user_suffix", "system_turn_suffix","observation_suffix"
};
static const char *const SparkModelResidentDeploymentAdapterMembers[] =
{
	"shared_object_path"
};
static const char *const SparkModelResidentDeploymentDriverMembers[] =
{
	"shared_object_path","program_name"
};
static const char *const SparkModelResidentDeploymentTransportMembers[] =
{
	"shared_object_path","mode","control_port_base"
};
static const char *const SparkModelResidentDeploymentRuntimeMembers[] =
{
	"max_inflight_submissions","max_active_sequences","max_input_rows",
	"resident_sequence_capacity","kv_logical_page_capacity",
	"kv_physical_page_capacity","output_vocabulary","max_sequence_positions","max_shared_input_rows",
	"streamed_prefill_min_tokens"
};
#define SPARK_MODEL_RESIDENT_DEPLOYMENT_RUNTIME_REQUIRED_MEMBER_COUNT 7u
static const char *const SparkModelResidentDeploymentNodeMembers[] =
{
	"rank_index","stage_index","runtime_root","node_target","transport_host",
	"adapter_configuration_path","kv_backing_directory", "kv_backing_maximum_bytes","control_endpoint","kv_partition",
	"kv_snapshot_directory"
};
#define SPARK_MODEL_RESIDENT_DEPLOYMENT_NODE_REQUIRED_MEMBER_COUNT 10u
static const char *const SparkModelResidentDeploymentUnixMembers[] =
{
	"kind","path"
};
static const char *const SparkModelResidentDeploymentTcpMembers[] =
{
	"kind","host","port"
};

static int32_t SparkModelResidentDeploymentMember(const SparkJsonDocument *document, int32_t object, const char *name)
{
	return(SparkJsonFindObjectMember(document,object,name));
}

static SparkStatus SparkModelResidentDeploymentObject(const SparkJsonDocument *document, int32_t parent, const char *name,
	int32_t *object)
{
	*object = SparkModelResidentDeploymentMember(document,parent,name);
	return(*object >= 0 && SparkJsonTokenIsType(document,*object,SPARK_JSON_TOKEN_OBJECT) ? SPARK_STATUS_OK : SPARK_STATUS_SCHEMA_ERROR);
}

static SparkStatus SparkModelResidentDeploymentString(const SparkJsonDocument *document, int32_t object, const char *name,
	char **value)
{
	int32_t token;
	token = SparkModelResidentDeploymentMember(document,object,name);
	return(token < 0 || !SparkJsonTokenIsType(document,token,SPARK_JSON_TOKEN_STRING) ? SPARK_STATUS_SCHEMA_ERROR : SparkJsonCopyString(document,token,value));
}

static SparkStatus SparkModelResidentDeploymentUnsigned(const SparkJsonDocument *document, int32_t object, const char *name,
	uint32_t *value)
{
	int32_t token;
	token = SparkModelResidentDeploymentMember(document,object,name);
	return(token < 0 ? SPARK_STATUS_SCHEMA_ERROR : SparkJsonGetUInt32(document,token,value));
}

static SparkStatus SparkModelResidentDeploymentUnsigned64(const SparkJsonDocument *document,
	int32_t object, const char *name, uint64_t *value)
{
	int32_t token;
	token = SparkModelResidentDeploymentMember(document,object,name);
	return(token < 0 ? SPARK_STATUS_SCHEMA_ERROR :
		SparkJsonGetUInt64(document,token,value));
}

static SparkStatus SparkModelResidentDeploymentNullableString(const SparkJsonDocument *document,
	int32_t object, const char *name, char **value)
{
	char *raw;
	uint32_t raw_bytes;
	int32_t token;
	SparkStatus status;
	if ( value == 0 ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	*value = 0;
	token = SparkModelResidentDeploymentMember(document,object,name);
	if ( token < 0 ) SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	if ( SparkJsonTokenIsType(document,token,SPARK_JSON_TOKEN_STRING) )
		return(SparkJsonCopyString(document,token,value));
	status = SparkJsonCopyRawValue(document,token,&raw,&raw_bytes);
	if ( status != SPARK_STATUS_OK ) SPARK_RETURN(status);
	status = raw_bytes == 4u && strcmp(raw,"null") == 0 ? SPARK_STATUS_OK : SPARK_STATUS_SCHEMA_ERROR;
	free(raw);
	SPARK_RETURN(status);
}

static SparkStatus SparkModelResidentDeploymentValidateMembers(const SparkJsonDocument *document,
	int32_t object, const char *const *member_names, uint32_t member_count, uint32_t required_count);

static SparkStatus SparkModelResidentDeploymentOptionalDirectory(const SparkJsonDocument *document,
	int32_t object, char **directory)
{
	SparkStatus status = SPARK_STATUS_OK;
	*directory = 0;
	if ( SparkModelResidentDeploymentMember(document,object,"kv_snapshot_directory") >= 0 )
		status = SparkModelResidentDeploymentNullableString(document,object,"kv_snapshot_directory",directory);
	SPARK_RETURN(status);
}

static SparkStatus SparkModelResidentDeploymentParseEndpoint(const SparkJsonDocument *document,
	int32_t object, SparkModelResidentEndpoint *endpoint)
{
	char *kind,*value;
	SparkStatus status;
	memset(endpoint,0,sizeof(*endpoint));
	endpoint->abi_version = SPARK_MODEL_RESIDENT_ENDPOINT_ABI_VERSION;
	endpoint->descriptor_bytes = SPARK_MODEL_RESIDENT_ENDPOINT_BYTES;
	kind = 0;
	value = 0;
	status = SparkModelResidentDeploymentString(document,object,"kind",&kind);
	if ( status == SPARK_STATUS_OK && strcmp(kind,"unix") == 0 ) {
		endpoint->kind = SPARK_MODEL_RESIDENT_ENDPOINT_KIND_UNIX;
		status = SparkJsonValidateObjectMembersExact(document,object,SparkModelResidentDeploymentUnixMembers,2u);
		if ( status == SPARK_STATUS_OK )
			status = SparkModelResidentDeploymentString(document,object,"path",&value);
		endpoint->unix_socket_path = value;
	} else if ( status == SPARK_STATUS_OK && strcmp(kind,"tcp") == 0 ) {
		endpoint->kind = SPARK_MODEL_RESIDENT_ENDPOINT_KIND_TCP;
		status = SparkJsonValidateObjectMembersExact(document,object,SparkModelResidentDeploymentTcpMembers,3u);
		if ( status == SPARK_STATUS_OK )
			status = SparkModelResidentDeploymentString(document,object,"host",&value);
		endpoint->tcp_host = value;
		if ( status == SPARK_STATUS_OK )
			status = SparkModelResidentDeploymentUnsigned(document,object,"port",&endpoint->tcp_port);
	} else if ( status == SPARK_STATUS_OK )
		status = SPARK_STATUS_SCHEMA_ERROR;
	free(kind);
	return(status == SPARK_STATUS_OK ? SparkModelResidentEndpointValidate(endpoint) : status);
}

static SparkStatus SparkModelResidentDeploymentTextString(const SparkJsonDocument *document, int32_t object, const char *name, char **value_out);
static SparkStatus SparkModelResidentDeploymentNullableString(const SparkJsonDocument *document, int32_t object, const char *name, char **value_out);

typedef struct SparkDeploymentU32Field { const char *name; uint32_t *target; } SparkDeploymentU32Field;
typedef struct SparkDeploymentStrField { const char *name; char **target; uint8_t kind; } SparkDeploymentStrField;

static SparkStatus SparkModelResidentDeploymentReadU32Fields(const SparkJsonDocument *document, int32_t object,
	const SparkDeploymentU32Field *fields, size_t count)
{
	for (size_t i = 0u; i < count; i++) {
		SparkStatus status = SparkModelResidentDeploymentUnsigned(document, object, fields[i].name, fields[i].target);
		if ( status != SPARK_STATUS_OK ) return status;
	}
	return SPARK_STATUS_OK;
}

static SparkStatus SparkModelResidentDeploymentReadStrFields(const SparkJsonDocument *document, int32_t object,
	const SparkDeploymentStrField *fields, size_t count)
{
	for (size_t i = 0u; i < count; i++) {
		SparkStatus status = SPARK_STATUS_OK;
		if ( fields[i].kind == 0u )
			status = SparkModelResidentDeploymentString(document, object, fields[i].name, fields[i].target);
		else if ( fields[i].kind == 1u )
			status = SparkModelResidentDeploymentTextString(document, object, fields[i].name, fields[i].target);
		else if ( fields[i].kind == 2u )
			status = SparkModelResidentDeploymentNullableString(document, object, fields[i].name, fields[i].target);
		else if ( SparkModelResidentDeploymentMember(document, object, fields[i].name) >= 0 )
			status = SparkModelResidentDeploymentTextString(document, object, fields[i].name, fields[i].target);
		if ( status != SPARK_STATUS_OK ) return status;
	}
	return SPARK_STATUS_OK;
}

static SparkStatus SparkModelResidentDeploymentParseNode(const SparkJsonDocument *document,
	int32_t object, SparkModelResidentDeploymentNode *node)
{
	int32_t endpoint;
	SparkStatus status;
	const SparkDeploymentU32Field u32_fields[] = {
		{"rank_index", &node->rank_index}, {"stage_index", &node->stage_index}
	};
	const SparkDeploymentStrField str_fields[] = {
		{"runtime_root", &node->runtime_root, 0u},
		{"node_target", &node->node_target, 0u},
		{"transport_host", &node->transport_host, 0u},
		{"adapter_configuration_path", &node->adapter_configuration_path, 0u},
		{"kv_backing_directory", &node->kv_backing_directory, 0u},
		{"kv_partition", &node->kv_partition, 0u}
	};
	if ( !SparkJsonTokenIsType(document, object, SPARK_JSON_TOKEN_OBJECT) )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	status = SparkModelResidentDeploymentValidateMembers(document, object, SparkModelResidentDeploymentNodeMembers,
		sizeof(SparkModelResidentDeploymentNodeMembers) / sizeof(SparkModelResidentDeploymentNodeMembers[0]),
		SPARK_MODEL_RESIDENT_DEPLOYMENT_NODE_REQUIRED_MEMBER_COUNT);
	if ( status == SPARK_STATUS_OK ) status = SparkModelResidentDeploymentReadU32Fields(document, object, u32_fields, 2u);
	if ( status == SPARK_STATUS_OK ) status = SparkModelResidentDeploymentReadStrFields(document, object, str_fields, 6u);
	if ( status == SPARK_STATUS_OK ) status = SparkModelResidentDeploymentUnsigned64(document, object, "kv_backing_maximum_bytes", &node->kv_backing_maximum_bytes);
	if ( status == SPARK_STATUS_OK ) status = SparkModelResidentDeploymentOptionalDirectory(document, object, &node->kv_snapshot_directory);
	endpoint = status == SPARK_STATUS_OK ? SparkModelResidentDeploymentMember(document, object, "control_endpoint") : -1;
	if ( status == SPARK_STATUS_OK && !SparkJsonTokenIsType(document, endpoint, SPARK_JSON_TOKEN_OBJECT) )
		status = SPARK_STATUS_SCHEMA_ERROR;
	return status == SPARK_STATUS_OK ? SparkModelResidentDeploymentParseEndpoint(document, endpoint, &node->control_endpoint) : status;
}

static int32_t SparkModelResidentDeploymentNextDirectChild(const SparkJsonDocument *document,
	int32_t parent, int32_t previous)
{
	int32_t token_index;
	token_index = previous + 1;
	while ( token_index >= 0 && (uint32_t)token_index < document->token_count ) {
		if ( document->tokens[token_index].parent == parent ) return(token_index);
		token_index++;
	}
	return(-1);
}

static SparkStatus SparkModelResidentDeploymentMatchMember(const SparkJsonDocument *document,
	int32_t key_token_index, const char *const *member_names, uint32_t member_count, uint32_t *member_index_out)
{
	uint32_t member_index,match_count;
	if ( !SparkJsonTokenIsType(document,key_token_index,SPARK_JSON_TOKEN_STRING) )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	match_count = 0u;
	for (member_index=0u; member_index<member_count; member_index++)
		if ( SparkJsonStringEquals(document,key_token_index,member_names[member_index]) ) {
			match_count++;
			*member_index_out = member_index;
		}
	if ( match_count != 1u ) SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	return(SPARK_STATUS_OK);
}

static SparkStatus SparkModelResidentDeploymentValidateMembers(const SparkJsonDocument *document,
	int32_t object, const char *const *member_names, uint32_t member_count, uint32_t required_count)
{
	uint8_t seen[SPARK_MODEL_RESIDENT_DEPLOYMENT_MAX_OBJECT_MEMBER_COUNT];
	uint32_t child_index,member_index,required_seen_count;
	int32_t key_token_index;
	SparkStatus status;
	if ( !SparkJsonTokenIsType(document,object,SPARK_JSON_TOKEN_OBJECT) || member_count > SPARK_MODEL_RESIDENT_DEPLOYMENT_MAX_OBJECT_MEMBER_COUNT || required_count > member_count )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	memset(seen,0,sizeof(seen));
	required_seen_count = 0u;
	child_index = 0u;
	for (key_token_index=SparkModelResidentDeploymentNextDirectChild(document,object,object); key_token_index>=0; key_token_index=SparkModelResidentDeploymentNextDirectChild(document,object,key_token_index),child_index++) {
		if ( (child_index & 1u) != 0u ) continue;
		status = SparkModelResidentDeploymentMatchMember(document,key_token_index,member_names,member_count,&member_index);
		if ( status != SPARK_STATUS_OK ) SPARK_RETURN(status);
		if ( seen[member_index] != 0u ) SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
		seen[member_index] = 1u;
		required_seen_count += member_index < required_count ? 1u : 0u;
	}
	if ( required_seen_count != required_count ) SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	return(SPARK_STATUS_OK);
}

static SparkStatus SparkModelResidentDeploymentParseRuntime(const SparkJsonDocument *document,
	int32_t object, SparkModelResidentDeployment *deployment)
{
	SparkModelServingRuntimeLimits *limits;
	SparkStatus status;
	limits = &deployment->runtime_limits;
	memset(limits,0,sizeof(*limits));
	limits->abi_version = SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION;
	limits->descriptor_bytes = SPARK_MODEL_SERVING_RUNTIME_LIMITS_BYTES;
	deployment->max_sequence_positions = 0u;
	deployment->max_shared_input_row_count = 0u;
	status = SparkModelResidentDeploymentValidateMembers(document,object,SparkModelResidentDeploymentRuntimeMembers,sizeof(SparkModelResidentDeploymentRuntimeMembers) / sizeof(SparkModelResidentDeploymentRuntimeMembers[0]),SPARK_MODEL_RESIDENT_DEPLOYMENT_RUNTIME_REQUIRED_MEMBER_COUNT);
	if ( status == SPARK_STATUS_OK && SparkJsonFindObjectMember(document,object,"max_sequence_positions") >= 0 )
		status = SparkModelResidentDeploymentUnsigned(document,object,"max_sequence_positions",&deployment->max_sequence_positions);
	if ( status == SPARK_STATUS_OK && SparkJsonFindObjectMember(document,object,"max_sequence_positions") >= 0 && deployment->max_sequence_positions < 2u )
		status = SPARK_STATUS_SCHEMA_ERROR;
	if ( status == SPARK_STATUS_OK && SparkJsonFindObjectMember(document,object,"max_shared_input_rows") >= 0 )
		status = SparkModelResidentDeploymentUnsigned(document,object,"max_shared_input_rows",&deployment->max_shared_input_row_count);
	if ( status == SPARK_STATUS_OK && SparkJsonFindObjectMember(document,object,"max_shared_input_rows") >= 0 && deployment->max_shared_input_row_count == 0u )
		status = SPARK_STATUS_SCHEMA_ERROR;
	deployment->streamed_prefill_min_tokens = 0u;
	if ( status == SPARK_STATUS_OK && SparkJsonFindObjectMember(document,object,"streamed_prefill_min_tokens") >= 0 )
		status = SparkModelResidentDeploymentUnsigned(document,object,"streamed_prefill_min_tokens",&deployment->streamed_prefill_min_tokens);
	if ( status == SPARK_STATUS_OK && deployment->streamed_prefill_min_tokens == 1u )
		status = SPARK_STATUS_SCHEMA_ERROR;
	if ( status == SPARK_STATUS_OK ) {
		const SparkDeploymentU32Field limit_fields[] = {
			{"max_inflight_submissions", &limits->max_inflight_submission_count},
			{"max_active_sequences", &limits->max_active_sequence_count},
			{"max_input_rows", &limits->max_input_row_count},
			{"resident_sequence_capacity", &limits->resident_sequence_capacity},
			{"kv_logical_page_capacity", &limits->kv_logical_page_capacity},
			{"kv_physical_page_capacity", &limits->kv_physical_page_capacity},
			{"output_vocabulary", &limits->output_vocabulary}
		};
		status = SparkModelResidentDeploymentReadU32Fields(document, object, limit_fields, 7u);
	}
	if ( status == SPARK_STATUS_OK && limits->output_vocabulary == 0u )
		status = SPARK_STATUS_SCHEMA_ERROR;
	SPARK_RETURN(status);
}

static SparkStatus SparkModelResidentDeploymentParseAdapter(const SparkJsonDocument *document,
	int32_t root, SparkModelResidentDeployment *deployment)
{
	int32_t object;
	SparkStatus status;
	status = SparkModelResidentDeploymentObject(document,root,"adapter",&object);
	if ( status == SPARK_STATUS_OK )
		status = SparkJsonValidateObjectMembersExact(document,object,SparkModelResidentDeploymentAdapterMembers,1u);
	return(status == SPARK_STATUS_OK ? SparkModelResidentDeploymentString(document,object,"shared_object_path",&deployment->adapter_shared_object_path) : status);
}

static SparkStatus SparkModelResidentDeploymentParseDriver(const SparkJsonDocument *document,
	int32_t root, SparkModelResidentDeployment *deployment)
{
	int32_t object;
	SparkStatus status;
	status = SparkModelResidentDeploymentObject(document,root,"driver",&object);
	if ( status == SPARK_STATUS_OK )
		status = SparkJsonValidateObjectMembersExact(document,object,SparkModelResidentDeploymentDriverMembers,2u);
	if ( status == SPARK_STATUS_OK )
		status = SparkModelResidentDeploymentString(document,object,"shared_object_path",&deployment->driver_shared_object_path);
	return(status == SPARK_STATUS_OK ? SparkModelResidentDeploymentString(document,object,"program_name",&deployment->driver_program_name) : status);
}

static SparkStatus SparkModelResidentDeploymentParseTransport(const SparkJsonDocument *document,
	int32_t root, SparkModelResidentDeployment *deployment)
{
	int32_t object;
	SparkStatus status;
	status = SparkModelResidentDeploymentObject(document,root,"transport",&object);
	if ( status == SPARK_STATUS_OK )
		status = SparkJsonValidateObjectMembersExact(document,object,SparkModelResidentDeploymentTransportMembers,3u);
	if ( status == SPARK_STATUS_OK )
		status = SparkModelResidentDeploymentString(document,object,"shared_object_path",&deployment->transport_shared_object_path);
	if ( status == SPARK_STATUS_OK )
		status = SparkModelResidentDeploymentString(document,object,"mode",&deployment->transport_mode);
	return(status == SPARK_STATUS_OK ? SparkModelResidentDeploymentUnsigned(document,object,"control_port_base",&deployment->transport_control_port_base) : status);
}

static SparkStatus SparkModelResidentDeploymentParseEos(const SparkJsonDocument *document,
	int32_t root, SparkModelResidentDeployment *deployment)
{
	int32_t array,element;
	uint32_t index,prior;
	SparkStatus status;
	array = SparkModelResidentDeploymentMember(document,root,"eos_token_ids");
	if ( array < 0 ) return(SPARK_STATUS_OK);
	if ( SparkJsonTokenIsType(document,array,SPARK_JSON_TOKEN_ARRAY) == 0 )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	{
		uint32_t count = SparkJsonGetArrayElementCount(document,array);
		if ( count == 0u || count > SPARK_MODEL_RESIDENT_DEPLOYMENT_MAX_EOS_TOKEN_COUNT )
			SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
		deployment->eos_token_count = count;
	}
	element = SparkJsonGetArrayElementFirst(document,array);
	for (index=0u; index<deployment->eos_token_count; index++) {
		status = SparkJsonGetUInt32(document,element,&deployment->eos_token_ids[index]);
		if ( status != SPARK_STATUS_OK ) SPARK_RETURN(status);
		for (prior=0u; prior<index; prior++)
			if ( deployment->eos_token_ids[index] == deployment->eos_token_ids[prior] )
				SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
		element = SparkJsonGetArrayElementNext(document,array,element);
	}
	return(SPARK_STATUS_OK);
}

static SparkStatus SparkModelResidentDeploymentParseTokenizer(const SparkJsonDocument *document,
	int32_t root, SparkModelResidentDeployment *deployment)
{
	int32_t object,prefix;
	SparkStatus status;
	object = SparkModelResidentDeploymentMember(document,root,"tokenizer");
	if ( object < 0 ) {
		deployment->tokenizer_asset_path = 0;
		return(SPARK_STATUS_OK);
	}
	if ( !SparkJsonTokenIsType(document,object,SPARK_JSON_TOKEN_OBJECT) )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	{
		const char *members[4] = { SparkModelResidentDeploymentTokenizerMembers[0],SparkModelResidentDeploymentTokenizerMembers[1],
			SparkModelResidentDeploymentTokenizerMembers[2],"text_prompt_prefix_token_ids" };
		prefix = SparkModelResidentDeploymentMember(document,object,"text_prompt_prefix_token_ids");
		status = SparkJsonValidateObjectMembersExact(document,object,members,prefix >= 0 ? 4u : 3u);
	}
	if ( status != SPARK_STATUS_OK ) SPARK_RETURN(status);
	status = SparkModelResidentDeploymentString(document,object,"path",&deployment->tokenizer_asset_path);
	if ( status == SPARK_STATUS_OK )
		status = SparkModelResidentDeploymentUnsigned(document,object,"vocabulary_size",&deployment->tokenizer_vocabulary_size);
	if ( status == SPARK_STATUS_OK )
		status = SparkModelResidentDeploymentString(document,object,"sha256",&deployment->tokenizer_asset_sha256);
	if ( status == SPARK_STATUS_OK && (deployment->tokenizer_vocabulary_size == 0u ||
			!SparkSha256HexIsValid(deployment->tokenizer_asset_sha256)) )
		status = SPARK_STATUS_SCHEMA_ERROR;
	deployment->tokenizer_text_prompt_prefix_count = 0u;
	if ( status == SPARK_STATUS_OK && prefix >= 0 ) {
		uint32_t index;
		int32_t element;
		if ( !SparkJsonTokenIsType(document,prefix,SPARK_JSON_TOKEN_ARRAY) )
			SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
		{
			uint32_t count = SparkJsonGetArrayElementCount(document,prefix);
			if ( count == 0u || count > SPARK_MODEL_RESIDENT_DEPLOYMENT_MAX_TEXT_PROMPT_PREFIX_COUNT )
				SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
			deployment->tokenizer_text_prompt_prefix_count = count;
		}
		element = SparkJsonGetArrayElementFirst(document,prefix);
		for (index=0u; index<deployment->tokenizer_text_prompt_prefix_count; index++) {
			status = SparkJsonGetUInt32(document,element,&deployment->tokenizer_text_prompt_prefix_ids[index]);
			if ( status != SPARK_STATUS_OK ) SPARK_RETURN(status);
			if ( deployment->tokenizer_text_prompt_prefix_ids[index] >= deployment->tokenizer_vocabulary_size )
				SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
			element = SparkJsonGetArrayElementNext(document,prefix,element);
		}
	}
	SPARK_RETURN(status);
}

static SparkStatus SparkModelResidentDeploymentTextString(const SparkJsonDocument *document,
	int32_t object, const char *name, char **value)
{
	int32_t token;
	token = SparkModelResidentDeploymentMember(document,object,name);
	if ( token < 0 || !SparkJsonTokenIsType(document,token,SPARK_JSON_TOKEN_STRING) )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	return(SparkJsonCopyString(document,token,value));
}

static SparkStatus SparkModelResidentDeploymentValidateChatTemplateMembers(const SparkJsonDocument *document,
	int32_t object, uint32_t *suffixed)
{
	static const char *const optional[] = { "assistant_suffix","control_markers","plain_prefix","system_suffix","system_suffix_thinking",
		"user_suffix","system_turn_suffix","observation_suffix" };
	const uint32_t optional_count = (uint32_t)(sizeof(optional) / sizeof(optional[0]));
	const char *members[sizeof(SparkModelResidentDeploymentChatTemplateMembers) / sizeof(SparkModelResidentDeploymentChatTemplateMembers[0])];
	uint32_t count = 0u,index;
	for ( index = 0u; index < sizeof(members) / sizeof(members[0]) - optional_count; index++ )
		members[count++] = SparkModelResidentDeploymentChatTemplateMembers[index];
	for ( index = 0u; index < optional_count; index++ )
		if ( SparkModelResidentDeploymentMember(document,object,optional[index]) >= 0 )
			members[count++] = optional[index];
	*suffixed = SparkModelResidentDeploymentMember(document,object,"assistant_suffix") >= 0 ? 1u : 0u;
	return(SparkJsonValidateObjectMembersExact(document,object,members,count));
}

static SparkStatus SparkModelResidentDeploymentParseControlMarkers(const SparkJsonDocument *document,
	int32_t object, SparkModelResidentChatTemplate *chat)
{
	int32_t array = SparkModelResidentDeploymentMember(document,object,"control_markers");
	int32_t element;
	uint32_t index;
	SparkStatus status;
	if ( array < 0 ) return(SPARK_STATUS_OK);
	if ( !SparkJsonTokenIsType(document,array,SPARK_JSON_TOKEN_ARRAY) )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	{
		uint32_t count = SparkJsonGetArrayElementCount(document,array);
		if ( count == 0u || count > SPARK_MODEL_RESIDENT_CHAT_TEMPLATE_MAX_STOP_MARKERS )
			SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
		chat->control_marker_count = count;
	}
	for (index=0u; index<chat->control_marker_count; index++) {
		element = SparkJsonGetArrayElement(document,array,index);
		if ( !SparkJsonTokenIsType(document,element,SPARK_JSON_TOKEN_STRING) )
			SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
		status = SparkJsonCopyString(document,element,&chat->control_markers[index]);
		if ( status != SPARK_STATUS_OK ) SPARK_RETURN(status);
		if ( chat->control_markers[index][0] == '\0' ) SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	return(SPARK_STATUS_OK);
}

static SparkStatus SparkModelResidentDeploymentParseChatTemplate(const SparkJsonDocument *document,
	int32_t root, SparkModelResidentDeployment *deployment)
{
	SparkModelResidentChatTemplate *chat = &deployment->chat_template;
	int32_t object,array,element;
	uint32_t index,suffixed;
	SparkStatus status;
	object = SparkModelResidentDeploymentMember(document,root,"chat_template");
	if ( object < 0 ) return(SPARK_STATUS_OK);
	if ( !SparkJsonTokenIsType(document,object,SPARK_JSON_TOKEN_OBJECT) )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	status = SparkModelResidentDeploymentValidateChatTemplateMembers(document, object, &suffixed);
	if ( status == SPARK_STATUS_OK && suffixed != 0u )
		status = SparkModelResidentDeploymentTextString(document, object, "assistant_suffix", &chat->assistant_suffix);
	if ( status == SPARK_STATUS_OK ) {
		const SparkDeploymentStrField chat_fields[] = {
			{"prefix", &chat->prefix, 1u}, {"thinking_prefix", &chat->thinking_prefix, 1u},
			{"plain_prefix", &chat->plain_prefix, 3u}, {"system_suffix", &chat->system_suffix, 3u},
			{"system_suffix_thinking", &chat->system_suffix_thinking, 3u}, {"user_suffix", &chat->user_suffix, 3u},
			{"system_turn_suffix", &chat->system_turn_suffix, 3u}, {"observation_suffix", &chat->observation_suffix, 3u},
			{"system", &chat->system, 2u}, {"system_thinking", &chat->system_thinking, 2u},
			{"user", &chat->user, 1u}, {"observation", &chat->observation, 2u},
			{"assistant", &chat->assistant, 1u}, {"assistant_thinking", &chat->assistant_thinking, 2u},
			{"turn_suffix", &chat->turn_suffix, 1u}, {"generation", &chat->generation, 1u},
			{"generation_thinking", &chat->generation_thinking, 2u}
		};
		status = SparkModelResidentDeploymentReadStrFields(document, object, chat_fields, sizeof(chat_fields) / sizeof(chat_fields[0]));
	}
	if ( status != SPARK_STATUS_OK ) SPARK_RETURN(status);
	if ( chat->user[0] == '\0' || chat->assistant[0] == '\0' || chat->generation[0] == '\0' ||
		(chat->system == 0) != (chat->system_thinking == 0) ||
		(chat->assistant_thinking == 0) != (chat->generation_thinking == 0) ||
		(chat->generation_thinking == 0 && chat->thinking_prefix[0] != '\0') ||
		(chat->system == 0 && (chat->system_suffix != 0 || chat->system_suffix_thinking != 0 || chat->system_turn_suffix != 0)) ||
		(chat->observation == 0 && chat->observation_suffix != 0) ||
		(chat->generation_thinking == 0 && chat->system_suffix_thinking != 0) )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	array = SparkModelResidentDeploymentMember(document,object,"stop_markers");
	if ( !SparkJsonTokenIsType(document,array,SPARK_JSON_TOKEN_ARRAY) )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	{
		uint32_t count = SparkJsonGetArrayElementCount(document,array);
		if ( count == 0u || count > SPARK_MODEL_RESIDENT_CHAT_TEMPLATE_MAX_STOP_MARKERS )
			SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
		chat->stop_marker_count = count;
	}
	for (index=0u; index<chat->stop_marker_count; index++) {
		element = SparkJsonGetArrayElement(document,array,index);
		if ( !SparkJsonTokenIsType(document,element,SPARK_JSON_TOKEN_STRING) )
			SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
		status = SparkJsonCopyString(document,element,&chat->stop_markers[index]);
		if ( status != SPARK_STATUS_OK ) SPARK_RETURN(status);
		if ( chat->stop_markers[index][0] == '\0' ) SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	status = SparkModelResidentDeploymentParseControlMarkers(document,object,chat);
	if ( status != SPARK_STATUS_OK ) SPARK_RETURN(status);
	chat->declared = 1u;
	return(SPARK_STATUS_OK);
}

static SparkStatus SparkModelResidentDeploymentParseWeightd(const SparkJsonDocument *document,
	int32_t root, SparkModelResidentDeployment *deployment)
{
	static const char *const members[] = { "socket_path" };
	int32_t object;
	SparkStatus status;
	object = SparkModelResidentDeploymentMember(document,root,"weightd");
	if ( object < 0 ) {
		deployment->weightd_socket_path = 0;
		return(SPARK_STATUS_OK);
	}
	if ( !SparkJsonTokenIsType(document,object,SPARK_JSON_TOKEN_OBJECT) )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	status = SparkJsonValidateObjectMembersExact(document,object,members,1u);
	return(status == SPARK_STATUS_OK ? SparkModelResidentDeploymentString(document,object,"socket_path",&deployment->weightd_socket_path) : status);
}

static SparkStatus SparkModelResidentDeploymentParseDraftServer(const SparkJsonDocument *document,
	int32_t root, SparkModelResidentDeployment *deployment) {
	static const char *const members[] = {
		"host","port","target_model","depth","wait_ms","min_confidence","draft_rate_floor" };
	SparkModelResidentDraftServer *server = &deployment->draft_server;
	char *target = 0;
	int32_t object,token;
	SparkStatus status;
	object = SparkModelResidentDeploymentMember(document,root,"draft_server");
	if ( object < 0 ) return SPARK_STATUS_OK;
	if ( !SparkJsonTokenIsType(document,object,SPARK_JSON_TOKEN_OBJECT) ) SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	status = SparkJsonValidateObjectMembersKnown(document,object,members,sizeof(members) / sizeof(members[0]),0);
	if ( status == SPARK_STATUS_OK ) status = SparkModelResidentDeploymentString(document,object,"host",&server->host);
	if ( status == SPARK_STATUS_OK ) status = SparkModelResidentDeploymentUnsigned(document,object,"port",&server->port);
	if ( status == SPARK_STATUS_OK ) status = SparkModelResidentDeploymentString(document,object,"target_model",&target);
	if ( status == SPARK_STATUS_OK ) status = SparkModelResidentDeploymentUnsigned(document,object,"depth",&server->depth);
	if ( status == 0 ) status = SparkModelResidentDeploymentUnsigned(document,object,"wait_ms",&server->wait_ms);
	token = status == SPARK_STATUS_OK ? SparkModelResidentDeploymentMember(document,object,"min_confidence") : -1;
	if ( status == SPARK_STATUS_OK && (token < 0 || SparkJsonGetFloat(document,token,&server->min_confidence) != SPARK_STATUS_OK) )
		status = SPARK_STATUS_SCHEMA_ERROR;
	token = status == SPARK_STATUS_OK ? SparkModelResidentDeploymentMember(document,object,"draft_rate_floor") : -1;
	if ( token >= 0 && (SparkJsonGetFloat(document,token,&server->draft_rate_floor) != SPARK_STATUS_OK ||
		!(server->draft_rate_floor > 0.0f && server->draft_rate_floor <= 1.0f)) ) status = SPARK_STATUS_SCHEMA_ERROR;
	if ( status == SPARK_STATUS_OK && (server->host[0] == '\0' || server->port == 0u || server->port > 65535u || target[0] == '\0' ||
		strlen(target) >= sizeof(server->target_model) || server->depth == 0u || server->depth > SPARK_MODEL_RESIDENT_DRAFT_MAX_DEPTH ||
		server->wait_ms == 0u || server->wait_ms > SPARK_MODEL_RESIDENT_DRAFT_MAX_WAIT_MS ||
		!(server->min_confidence >= 0.0f && server->min_confidence < 1.0f)) )
		status = SPARK_STATUS_SCHEMA_ERROR;
	if ( status == SPARK_STATUS_OK )
		memcpy(server->target_model,target,strlen(target) + 1u);
	free(target);
	SPARK_RETURN(status);
}

static SparkStatus SparkModelResidentDeploymentParseNodes(const SparkJsonDocument *document,
	int32_t root, SparkModelResidentDeployment *deployment)
{
	int32_t array,object;
	SparkStatus status;
	uint32_t index;
	array = SparkModelResidentDeploymentMember(document,root,"nodes");
	if ( !SparkJsonTokenIsType(document,array,SPARK_JSON_TOKEN_ARRAY) )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	{
		uint32_t count = SparkJsonGetArrayElementCount(document,array);
		if ( count == 0u || count > SPARK_MODEL_RESIDENT_DEPLOYMENT_MAX_NODE_COUNT )
			SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
		deployment->node_count = count;
	}
	status = SPARK_STATUS_OK;
	for (index=0u; status==SPARK_STATUS_OK && index<deployment->node_count; index++) {
		object = SparkJsonGetArrayElement(document,array,index);
		status = SparkModelResidentDeploymentParseNode(document,object,&deployment->nodes[index]);
	}
	SPARK_RETURN(status);
}

static uint32_t SparkModelResidentDeploymentHasText(const char *text)
{
	return(text != 0 && text[0] != '\0' ? 1u : 0u);
}

static uint32_t SparkModelResidentDeploymentEndpointsEqual(const SparkModelResidentEndpoint *left,
	const SparkModelResidentEndpoint *right)
{
	if ( left->kind != right->kind ) return(0u);
	if ( left->kind == SPARK_MODEL_RESIDENT_ENDPOINT_KIND_UNIX )
		return(strcmp(left->unix_socket_path,right->unix_socket_path) == 0 ? 1u : 0u);
	return(left->tcp_port == right->tcp_port && strcmp(left->tcp_host,right->tcp_host) == 0 ? 1u : 0u);
}

static uint32_t SparkDeploymentHostIsWildcard(const char *host)
{
	if ( strcmp(host, "0.0.0.0") == 0 )
		return(1u);
	if ( strcmp(host, "::") == 0 )
		return(1u);
	if ( strcmp(host, "*") == 0 )
		return(1u);
	return(0u);
}

static SparkStatus SparkDeploymentValidatePaths(const SparkModelResidentDeployment *deployment)
{
	if ( !SparkPathIsNormalized(deployment->adapter_shared_object_path, false) )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	if ( !SparkPathIsNormalized(deployment->driver_shared_object_path, false) )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	if ( SparkModelResidentDeploymentHasText(deployment->driver_program_name) == 0u )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	if ( !SparkPathIsNormalized(deployment->transport_shared_object_path, false) )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	if ( SparkModelResidentDeploymentHasText(deployment->transport_mode) == 0u )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	if ( deployment->tokenizer_asset_path != 0 && !SparkPathIsNormalized(deployment->tokenizer_asset_path, false) )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	if ( deployment->tokenizer_vocabulary_size != 0u &&
		deployment->runtime_limits.output_vocabulary != deployment->tokenizer_vocabulary_size )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	return(SPARK_STATUS_OK);
}

static SparkStatus SparkDeploymentValidateKvLimits(const SparkModelResidentDeployment *deployment)
{
	if ( (deployment->runtime_limits.kv_logical_page_capacity == 0u) !=
		(deployment->runtime_limits.kv_physical_page_capacity == 0u) )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( deployment->runtime_limits.kv_physical_page_capacity != 0u ) {
		if ( deployment->runtime_limits.kv_physical_page_capacity <
			deployment->runtime_limits.max_active_sequence_count )
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		if ( deployment->runtime_limits.kv_logical_page_capacity <
			deployment->runtime_limits.resident_sequence_capacity )
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		if ( deployment->runtime_limits.kv_physical_page_capacity >
			deployment->runtime_limits.kv_logical_page_capacity )
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	return(SPARK_STATUS_OK);
}

static SparkStatus SparkDeploymentValidateLimits(const SparkModelResidentDeployment *deployment)
{
	SparkStatus status;
	if ( deployment->runtime_limits.max_inflight_submission_count == 0u ||
		deployment->runtime_limits.max_inflight_submission_count >
		SPARK_MODEL_SERVING_ADAPTER_MAX_INFLIGHT_SUBMISSION_COUNT )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( deployment->runtime_limits.max_active_sequence_count == 0u ||
		deployment->runtime_limits.max_active_sequence_count >
		SPARK_MODEL_SERVING_ADAPTER_MAX_ACTIVE_SEQUENCE_COUNT )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( deployment->runtime_limits.max_input_row_count < deployment->runtime_limits.max_active_sequence_count ||
		deployment->runtime_limits.max_input_row_count > SPARK_MODEL_SERVING_ADAPTER_MAX_INPUT_ROW_COUNT )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( deployment->runtime_limits.resident_sequence_capacity <
		deployment->runtime_limits.max_active_sequence_count ||
		deployment->runtime_limits.resident_sequence_capacity >
		SPARK_MODEL_SERVING_ADAPTER_MAX_RESIDENT_SEQUENCE_COUNT )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( deployment->max_shared_input_row_count > deployment->runtime_limits.max_input_row_count )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	status = SparkDeploymentValidateKvLimits(deployment);
	if ( status != SPARK_STATUS_OK )
		return(status);
	if ( deployment->max_sequence_positions == 1u )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( strcmp(deployment->transport_mode, "host-rdma") != 0 )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( deployment->transport_control_port_base == 0u ||
		deployment->transport_control_port_base > UINT16_MAX - (deployment->node_count - 1u) )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return(SPARK_STATUS_OK);
}

static SparkStatus SparkDeploymentValidateNodePaths(const SparkModelResidentDeploymentNode *node)
{
	if ( !SparkPathIsNormalized(node->runtime_root, true) )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	if ( SparkModelResidentDeploymentHasText(node->node_target) == 0u )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	if ( SparkModelResidentDeploymentHasText(node->transport_host) == 0u )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	if ( !SparkPathIsNormalized(node->adapter_configuration_path, false) )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	if ( node->kv_backing_directory == 0 || !SparkPathIsNormalized(node->kv_backing_directory, true) )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	if ( node->kv_partition == 0 || !SparkPathIsNormalized(node->kv_partition, true) )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	if ( node->kv_snapshot_directory != 0 && !SparkPathIsNormalized(node->kv_snapshot_directory, true) )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	if ( SparkModelResidentEndpointValidate(&node->control_endpoint) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	return(SPARK_STATUS_OK);
}

static SparkStatus SparkDeploymentValidateNodeUnique(
	const SparkModelResidentDeployment *deployment,
	uint32_t index)
{
	const SparkModelResidentDeploymentNode *node;
	const SparkModelResidentDeploymentNode *other;
	uint32_t previous;
	node = &deployment->nodes[index];
	for (previous = 0u; previous < index; previous++) {
		other = &deployment->nodes[previous];
		if ( strcmp(node->transport_host, other->transport_host) == 0 )
			SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
		if ( SparkModelResidentDeploymentEndpointsEqual(&node->control_endpoint, &other->control_endpoint) != 0u )
			SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	return(SPARK_STATUS_OK);
}

static SparkStatus SparkDeploymentValidateNode(
	const SparkModelResidentDeployment *deployment,
	uint32_t index,
	uint8_t *ranks,
	uint8_t *stages)
{
	const SparkModelResidentDeploymentNode *node;
	SparkStatus status;
	node = &deployment->nodes[index];
	if ( node->rank_index >= deployment->node_count || node->stage_index >= deployment->node_count )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	if ( ranks[node->rank_index] != 0u || stages[node->stage_index] != 0u )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	status = SparkDeploymentValidateNodePaths(node);
	if ( status != SPARK_STATUS_OK )
		return(status);
	if ( SparkDeploymentHostIsWildcard(node->transport_host) != 0u )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( node->control_endpoint.kind == SPARK_MODEL_RESIDENT_ENDPOINT_KIND_TCP &&
		SparkDeploymentHostIsWildcard(node->control_endpoint.tcp_host) != 0u )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	status = SparkDeploymentValidateNodeUnique(deployment, index);
	if ( status != SPARK_STATUS_OK )
		return(status);
	ranks[node->rank_index] = 1u;
	stages[node->stage_index] = 1u;
	return(SPARK_STATUS_OK);
}

static SparkStatus SparkDeploymentValidateNodes(
	const SparkModelResidentDeployment *deployment,
	uint8_t *ranks,
	uint8_t *stages)
{
	uint32_t index;
	SparkStatus status;
	for (index = 0u; index < deployment->node_count; index++) {
		status = SparkDeploymentValidateNode(deployment, index, ranks, stages);
		if ( status != SPARK_STATUS_OK )
			return(status);
	}
	return(SPARK_STATUS_OK);
}

static SparkStatus SparkModelResidentDeploymentValidateStructure(const SparkModelResidentDeployment *deployment)
{
	uint8_t ranks[SPARK_MODEL_RESIDENT_DEPLOYMENT_MAX_NODE_COUNT];
	uint8_t stages[SPARK_MODEL_RESIDENT_DEPLOYMENT_MAX_NODE_COUNT];
	SparkStatus status;
	if ( deployment == 0 )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( deployment->abi_version != SPARK_MODEL_RESIDENT_DEPLOYMENT_ABI_VERSION ||
		deployment->descriptor_bytes != SPARK_MODEL_RESIDENT_DEPLOYMENT_BYTES )
		SPARK_FAIL(SPARK_STATUS_ABI_MISMATCH);
	if ( deployment->schema_version != SPARK_MODEL_RESIDENT_DEPLOYMENT_SCHEMA_VERSION ||
		deployment->node_count == 0u ||
		deployment->node_count > SPARK_MODEL_RESIDENT_DEPLOYMENT_MAX_NODE_COUNT ||
		deployment->coordinator_rank_index >= deployment->node_count )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	status = SparkDeploymentValidatePaths(deployment);
	if ( status != SPARK_STATUS_OK )
		return(status);
	memset(ranks, 0, sizeof(ranks));
	memset(stages, 0, sizeof(stages));
	status = SparkDeploymentValidateLimits(deployment);
	if ( status != SPARK_STATUS_OK )
		return(status);
	return(SparkDeploymentValidateNodes(deployment, ranks, stages));
}

void SparkModelResidentDeploymentReset(SparkModelResidentDeployment *deployment)
{
	if ( deployment == 0 ) return;
	memset(deployment,0,sizeof(*deployment));
	deployment->abi_version = SPARK_MODEL_RESIDENT_DEPLOYMENT_ABI_VERSION;
	deployment->descriptor_bytes = SPARK_MODEL_RESIDENT_DEPLOYMENT_BYTES;
}

void SparkModelResidentDeploymentDestroy(SparkModelResidentDeployment *deployment)
{
	uint32_t index;
	if ( deployment == 0 ) return;
	free(deployment->adapter_shared_object_path);
	free(deployment->driver_shared_object_path);
	free(deployment->driver_program_name);
	free(deployment->transport_shared_object_path);
	free(deployment->transport_mode);
	free(deployment->tokenizer_asset_path);
	free(deployment->tokenizer_asset_sha256);
	free(deployment->weightd_socket_path);
	free(deployment->draft_server.host);
	free(deployment->chat_template.prefix);
	free(deployment->chat_template.thinking_prefix);
	free(deployment->chat_template.plain_prefix);
	free(deployment->chat_template.system_suffix);
	free(deployment->chat_template.system_suffix_thinking);
	free(deployment->chat_template.system);
	free(deployment->chat_template.system_thinking);
	free(deployment->chat_template.user);
	free(deployment->chat_template.observation);
	free(deployment->chat_template.assistant);
	free(deployment->chat_template.assistant_thinking);
	free(deployment->chat_template.assistant_suffix);
	free(deployment->chat_template.user_suffix);
	free(deployment->chat_template.system_turn_suffix);
	free(deployment->chat_template.observation_suffix);
	for (uint32_t control = 0u; control < SPARK_MODEL_RESIDENT_CHAT_TEMPLATE_MAX_STOP_MARKERS; control++)
		free(deployment->chat_template.control_markers[control]);
	free(deployment->chat_template.turn_suffix);
	free(deployment->chat_template.generation);
	free(deployment->chat_template.generation_thinking);
	for (index=0u; index<SPARK_MODEL_RESIDENT_CHAT_TEMPLATE_MAX_STOP_MARKERS; index++)
		free(deployment->chat_template.stop_markers[index]);
	for (index=0u; index<SPARK_MODEL_RESIDENT_DEPLOYMENT_MAX_NODE_COUNT; index++) {
		free(deployment->nodes[index].runtime_root);
		free(deployment->nodes[index].node_target);
		free(deployment->nodes[index].transport_host);
		free(deployment->nodes[index].adapter_configuration_path);
		free(deployment->nodes[index].kv_backing_directory);
		free(deployment->nodes[index].kv_partition);
		free(deployment->nodes[index].kv_snapshot_directory);
		free((void *)deployment->nodes[index].control_endpoint.unix_socket_path);
		free((void *)deployment->nodes[index].control_endpoint.tcp_host);
	}
	SparkModelResidentDeploymentReset(deployment);
}

SparkStatus SparkModelResidentDeploymentLoad(const char *path, SparkModelResidentDeployment *deployment)
{
	SparkJsonDocument document;
	int32_t root,runtime_object;
	SparkStatus status;
	if ( path == 0 || path[0] == '\0' || deployment == 0 ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	SparkModelResidentDeploymentReset(deployment);
	SparkJsonDocumentReset(&document);
	status = SparkJsonLoadFile(path,&document);
	root = status == SPARK_STATUS_OK ? SparkJsonGetRootToken(&document) : -1;
	if ( status == SPARK_STATUS_OK && !SparkJsonTokenIsType(&document,root,SPARK_JSON_TOKEN_OBJECT) )
		status = SPARK_STATUS_SCHEMA_ERROR;
	if ( status == SPARK_STATUS_OK )
		status = SparkModelResidentDeploymentValidateMembers(&document,root,SparkModelResidentDeploymentRootMembers,sizeof(SparkModelResidentDeploymentRootMembers) / sizeof(SparkModelResidentDeploymentRootMembers[0]),SPARK_MODEL_RESIDENT_DEPLOYMENT_ROOT_REQUIRED_MEMBER_COUNT);
	if ( status == SPARK_STATUS_OK )
		status = SparkModelResidentDeploymentUnsigned(&document,root,"schema_version",&deployment->schema_version);
	if ( status == SPARK_STATUS_OK && deployment->schema_version != SPARK_MODEL_RESIDENT_DEPLOYMENT_SCHEMA_VERSION )
		status = SPARK_STATUS_SCHEMA_ERROR;
	if ( status == SPARK_STATUS_OK )
		status = SparkModelResidentDeploymentUnsigned(&document,root,"coordinator_rank_index",&deployment->coordinator_rank_index);
	if ( status == SPARK_STATUS_OK )
		status = SparkModelResidentDeploymentParseAdapter(&document,root,deployment);
	if ( status == SPARK_STATUS_OK )
		status = SparkModelResidentDeploymentParseDriver(&document,root,deployment);
	if ( status == SPARK_STATUS_OK )
		status = SparkModelResidentDeploymentParseTransport(&document,root,deployment);
	if ( status == SPARK_STATUS_OK )
		status = SparkModelResidentDeploymentParseTokenizer(&document,root,deployment);
	if ( status == SPARK_STATUS_OK )
		status = SparkModelResidentDeploymentParseEos(&document,root,deployment);
	if ( status == SPARK_STATUS_OK )
		status = SparkModelResidentDeploymentParseWeightd(&document,root,deployment);
	if ( status == SPARK_STATUS_OK )
		status = SparkModelResidentDeploymentParseDraftServer(&document,root,deployment);
	if ( status == SPARK_STATUS_OK )
		status = SparkModelResidentDeploymentParseChatTemplate(&document,root,deployment);
	if ( status == SPARK_STATUS_OK && SparkModelResidentDeploymentMember(&document,root,"request_inflight_budget_ms") >= 0 ) {
		status = SparkModelResidentDeploymentUnsigned(&document,root,"request_inflight_budget_ms",&deployment->request_inflight_budget_ms);
		if ( status == SPARK_STATUS_OK && deployment->request_inflight_budget_ms < 1000u )
			SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	if ( status == SPARK_STATUS_OK )
		status = SparkModelResidentDeploymentObject(&document,root,"runtime_limits",&runtime_object);
	if ( status == SPARK_STATUS_OK )
		status = SparkModelResidentDeploymentParseRuntime(&document,runtime_object,deployment);
	if ( status == SPARK_STATUS_OK )
		status = SparkModelResidentDeploymentParseNodes(&document,root,deployment);
	if ( status == SPARK_STATUS_OK )
		status = SparkModelResidentDeploymentValidateStructure(deployment);
	SparkJsonDocumentDestroy(&document);
	if ( status != SPARK_STATUS_OK )
		SparkModelResidentDeploymentDestroy(deployment);
	SPARK_RETURN(status);
}

SparkStatus SparkModelResidentDeploymentValidateForAdapter(const SparkModelResidentDeployment *deployment,
	const SparkModelServingAdapterDescriptor *descriptor)
{
	SparkStatus status;
	if ( deployment == 0 || descriptor == 0 ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	status = SparkModelResidentDeploymentValidateStructure(deployment);
	if ( status == SPARK_STATUS_OK )
		status = SparkModelServingAdapterValidateRuntimeLimits(descriptor,&deployment->runtime_limits);
	if ( status != SPARK_STATUS_OK ) SPARK_RETURN(status);
	if ( deployment->node_count != descriptor->stage_count || strcmp(deployment->driver_program_name,descriptor->driver_program_name) != 0 )
		SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
	return(SPARK_STATUS_OK);
}

const SparkModelResidentDeploymentNode *SparkModelResidentDeploymentFindRank(const SparkModelResidentDeployment *deployment,
	uint32_t rank_index)
{
	uint32_t index;
	if ( deployment == 0 || deployment->node_count > SPARK_MODEL_RESIDENT_DEPLOYMENT_MAX_NODE_COUNT )
		return(0);
	for (index=0u; index<deployment->node_count; index++)
		if ( deployment->nodes[index].rank_index == rank_index ) return(&deployment->nodes[index]);
	return(0);
}

const SparkModelResidentDeploymentNode *SparkModelResidentDeploymentFindStage(
	const SparkModelResidentDeployment *deployment, uint32_t stage_index)
{
	uint32_t index;
	if ( deployment == 0 || deployment->node_count > SPARK_MODEL_RESIDENT_DEPLOYMENT_MAX_NODE_COUNT )
		return(0);
	for (index=0u; index<deployment->node_count; index++)
		if ( deployment->nodes[index].stage_index == stage_index ) return(&deployment->nodes[index]);
	return(0);
}

SparkStatus SparkModelResidentDeploymentResolvePath(const SparkModelResidentDeploymentNode *node,
	const char *relative_path, char *resolved_path, uint32_t resolved_path_bytes)
{
	if ( node == 0 || resolved_path == 0 || resolved_path_bytes == 0u )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return(SparkResolveRuntimePath(node->runtime_root,relative_path,resolved_path,resolved_path_bytes));
}
