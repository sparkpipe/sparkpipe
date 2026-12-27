#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sparkpipe/spark_error_site.h"
#include "runtime/device/device_backend.h"
#include "runtime/device/nvrm/nvrm_cubin.h"

#define ELF_HEADER_BYTES 64u
#define ELF_SECTION_BYTES 64u
#define ELF_SYMBOL_BYTES 24u
#define ELF_REL_BYTES 16u
#define ELF_RELA_BYTES 24u
#define ELF_CLASS_64 2u
#define ELF_DATA_LITTLE 1u
#define ELF_MACHINE_CUDA 190u
#define ELF_SECTION_PROGBITS 1u
#define ELF_SECTION_SYMTAB 2u
#define ELF_SECTION_STRTAB 3u
#define ELF_SECTION_RELA 4u
#define ELF_SECTION_NOBITS 8u
#define CUBIN_BANK_MAX_BYTES 65536u
#define CUBIN_SHARED_PREFIX ".nv.shared."
#define CUBIN_DRIVER_CALL_PREFIX "__cuda_syscall"
#define ELF_SECTION_REL 9u
#define ELF_FLAG_ALLOC 2u
#define INFO_FORMAT_VALUE 4u
#define INFO_PARAMETER_BANK 0x0au
#define INFO_MINIMUM_STACK 0x12u
#define INFO_REGISTER_COUNT 0x2fu
#define RELOCATION_ADDRESS64 2u
#define RELOCATION_LOW32 0x38u
#define RELOCATION_HIGH32 0x39u
#define RELOCATION_FIELD_OFFSET 4u

typedef struct CubinSection {
	uint32_t type;
	uint64_t flags;
	uint64_t address;
	uint64_t offset;
	uint64_t bytes;
	uint32_t link;
	uint32_t info;
	uint64_t align;
	uint64_t entry_bytes;
	const char *label;
	uint64_t placed;
	uint32_t loaded;
} CubinSection;

typedef struct CubinReader {
	const uint8_t *blob;
	uint64_t bytes;
	const char *owner;
	CubinSection *sections;
	uint32_t count;
	const CubinSection *symbols;
	const CubinSection *symbol_names;
	uint64_t symbol_count;
} CubinReader;

typedef struct CubinRecord {
	uint32_t format;
	uint32_t attribute;
	uint32_t bytes;
	const uint8_t *data;
} CubinRecord;

#define CUBIN_REFUSE(code, reader, text) \
	do { \
		const SparkStatus cubin_status = SparkDeviceRecordError((code), "library_load", (reader)->owner, 0, (text)); \
		SPARK_FAIL(cubin_status); \
	} while (0)

static CubinSection *cubin_alloc_sections(uint32_t count)
{
	return (CubinSection *)calloc(count, sizeof(CubinSection));
}

static uint8_t *cubin_alloc_image(uint64_t cursor)
{
	return (uint8_t *)calloc(1u, (size_t)(cursor != 0u ? cursor : 1u));
}

static SparkNvrmCubinKernel *cubin_alloc_kernels(uint32_t count)
{
	return (SparkNvrmCubinKernel *)calloc(count, sizeof(SparkNvrmCubinKernel));
}

static SparkNvrmCubinRelocation *cubin_alloc_relocations(uint64_t total)
{
	return (SparkNvrmCubinRelocation *)calloc(
		(size_t)(total != 0u ? total : 1u), sizeof(SparkNvrmCubinRelocation));
}

static void cubin_free_reader(CubinReader *reader)
{
	free(reader->sections);
	reader->sections = 0;
}

static void cubin_free_buffers(SparkNvrmCubin *cubin)
{
	free(cubin->image);
	free(cubin->kernels);
	free(cubin->relocations);
}

static uint64_t CubinRead(const uint8_t *at, uint32_t width)
{
	uint64_t value = 0u;
	uint32_t index;
	for (index = width; index > 0u; index--) {
		value = (value << 8) | at[index - 1u];
	}
	return value;
}

static void CubinWrite(uint8_t *at, uint64_t value, uint32_t width)
{
	uint32_t index;
	for (index = 0u; index < width; index++) {
		at[index] = (uint8_t)(value >> (8u * index));
	}
}

static uint32_t CubinSpan(uint64_t offset, uint64_t bytes, uint64_t limit)
{
	return (offset <= limit && bytes <= limit - offset) ? 1u : 0u;
}

static const char *CubinString(const CubinReader *reader, const CubinSection *table, uint64_t offset)
{
	const char *start;
	if (table == 0 || offset >= table->bytes) {
		return 0;
	}
	start = (const char *)reader->blob + table->offset + offset;
	return memchr(start, '\0', (size_t)(table->bytes - offset)) != 0 ? start : 0;
}

static SparkStatus CubinHeader(CubinReader *reader, uint64_t *section_offset, uint32_t *names_index)
{
	const uint8_t *blob = reader->blob;
	uint64_t table_bytes;
	static const uint8_t elf_magic[4] = { 0x7fu, 'E', 'L', 'F' };
	if (reader->bytes < ELF_HEADER_BYTES || memcmp(blob, elf_magic, sizeof(elf_magic)) != 0) {
		CUBIN_REFUSE(SPARK_STATUS_PARSE_ERROR, reader, "not an ELF image");
	}
	if (blob[4] != ELF_CLASS_64 || blob[5] != ELF_DATA_LITTLE) {
		CUBIN_REFUSE(SPARK_STATUS_TARGET_MISMATCH, reader, "not a 64-bit little-endian ELF image");
	}
	if (CubinRead(blob + 18u, 2u) != ELF_MACHINE_CUDA) {
		CUBIN_REFUSE(SPARK_STATUS_TARGET_MISMATCH, reader, "the ELF image is not a GPU kernel image");
	}
	*section_offset = CubinRead(blob + 40u, 8u);
	reader->count = (uint32_t)CubinRead(blob + 60u, 2u);
	*names_index = (uint32_t)CubinRead(blob + 62u, 2u);
	table_bytes = (uint64_t)reader->count * ELF_SECTION_BYTES;
	if (CubinRead(blob + 58u, 2u) != ELF_SECTION_BYTES || reader->count == 0u) {
		CUBIN_REFUSE(SPARK_STATUS_PARSE_ERROR, reader, "the section header table runs past the image");
	}
	if (CubinSpan(*section_offset, table_bytes, reader->bytes) == 0u || *names_index >= reader->count) {
		CUBIN_REFUSE(SPARK_STATUS_PARSE_ERROR, reader, "the section header table runs past the image");
	}
	return SPARK_STATUS_OK;
}

static SparkStatus CubinReadSectionEntry(CubinReader *reader, uint64_t table, uint32_t index)
{
	const uint8_t *at = reader->blob + table + (uint64_t)index * ELF_SECTION_BYTES;
	CubinSection *section = &reader->sections[index];
	section->type = (uint32_t)CubinRead(at + 4u, 4u);
	section->flags = CubinRead(at + 8u, 8u);
	section->address = CubinRead(at + 16u, 8u);
	section->offset = CubinRead(at + 24u, 8u);
	section->bytes = CubinRead(at + 32u, 8u);
	section->link = (uint32_t)CubinRead(at + 40u, 4u);
	section->info = (uint32_t)CubinRead(at + 44u, 4u);
	section->align = CubinRead(at + 48u, 8u);
	section->entry_bytes = CubinRead(at + 56u, 8u);
	if (section->type != ELF_SECTION_NOBITS &&
		CubinSpan(section->offset, section->bytes, reader->bytes) == 0u) {
		CUBIN_REFUSE(SPARK_STATUS_PARSE_ERROR, reader, "a section runs past the image");
	}
	return SPARK_STATUS_OK;
}

static SparkStatus CubinSections(CubinReader *reader)
{
	uint64_t table = 0u;
	uint32_t names = 0u;
	uint32_t index;
	SparkStatus status = CubinHeader(reader, &table, &names);
	if (status != SPARK_STATUS_OK) {
		SPARK_FAIL(status);
	}
	reader->sections = cubin_alloc_sections(reader->count);
	if (reader->sections == 0) {
		CUBIN_REFUSE(SPARK_STATUS_CAPACITY_EXCEEDED, reader, "out of host memory for the section table");
	}
	for (index = 0u; index < reader->count; index++) {
		status = CubinReadSectionEntry(reader, table, index);
		if (status != SPARK_STATUS_OK) {
			SPARK_FAIL(status);
		}
	}
	if (reader->sections[names].type != ELF_SECTION_STRTAB) {
		CUBIN_REFUSE(SPARK_STATUS_PARSE_ERROR, reader, "the section name table is not a string table");
	}
	for (index = 0u; index < reader->count; index++) {
		const uint8_t *at = reader->blob + table + (uint64_t)index * ELF_SECTION_BYTES;
		reader->sections[index].label = CubinString(reader, &reader->sections[names], CubinRead(at, 4u));
		if (reader->sections[index].label == 0) {
			CUBIN_REFUSE(SPARK_STATUS_PARSE_ERROR, reader, "a section name is not a terminated string");
		}
	}
	return SPARK_STATUS_OK;
}

static SparkStatus CubinSymbols(CubinReader *reader)
{
	uint32_t index;
	for (index = 0u; index < reader->count; index++) {
		const CubinSection *section = &reader->sections[index];
		if (section->type != ELF_SECTION_SYMTAB) {
			continue;
		}
		if (reader->symbols != 0) {
			CUBIN_REFUSE(SPARK_STATUS_PARSE_ERROR, reader, "the image has two symbol tables");
		}
		if (section->entry_bytes != ELF_SYMBOL_BYTES ||
			section->bytes % ELF_SYMBOL_BYTES != 0u || section->link >= reader->count) {
			CUBIN_REFUSE(SPARK_STATUS_PARSE_ERROR, reader,
				"the symbol table has the wrong entry size or no string table");
		}
		if (reader->sections[section->link].type != ELF_SECTION_STRTAB) {
			CUBIN_REFUSE(SPARK_STATUS_PARSE_ERROR, reader,
				"the symbol string table is not a string table");
		}
		reader->symbols = section;
		reader->symbol_names = &reader->sections[section->link];
		reader->symbol_count = section->bytes / ELF_SYMBOL_BYTES;
	}
	if (reader->symbols == 0) {
		CUBIN_REFUSE(SPARK_STATUS_PARSE_ERROR, reader, "the image has no symbol table");
	}
	return SPARK_STATUS_OK;
}

static uint32_t CubinPlaced(const CubinSection *section)
{
	if ((section->flags & ELF_FLAG_ALLOC) == 0u) {
		return 0u;
	}
	if (section->type == ELF_SECTION_PROGBITS) {
		return 1u;
	}
	if (section->type == ELF_SECTION_NOBITS &&
		strncmp(section->label, CUBIN_SHARED_PREFIX, strlen(CUBIN_SHARED_PREFIX)) != 0) {
		return 1u;
	}
	return 0u;
}

static SparkStatus CubinPlaceSection(CubinReader *reader, CubinSection *section, uint64_t *cursor)
{
	uint64_t align = section->align > SPARK_NVRM_CUBIN_SECTION_ALIGN
		? section->align : SPARK_NVRM_CUBIN_SECTION_ALIGN;
	if (section->address != 0u) {
		CUBIN_REFUSE(SPARK_STATUS_UNSUPPORTED, reader, "a loaded section asks for a fixed address");
	}
	if ((align & (align - 1u)) != 0u) {
		CUBIN_REFUSE(SPARK_STATUS_PARSE_ERROR, reader, "a loaded section's alignment is not a power of two");
	}
	if (*cursor > UINT64_MAX - (align - 1u)) {
		CUBIN_REFUSE(SPARK_STATUS_PARSE_ERROR, reader, "a loaded section alignment overflows the image size");
	}
	section->placed = (*cursor + align - 1u) & ~(align - 1u);
	if (section->bytes > UINT64_MAX - section->placed) {
		CUBIN_REFUSE(SPARK_STATUS_PARSE_ERROR, reader, "a loaded section overflows the image size");
	}
	section->loaded = 1u;
	*cursor = section->placed + section->bytes;
	return SPARK_STATUS_OK;
}

static SparkStatus CubinLayout(CubinReader *reader, SparkNvrmCubin *cubin)
{
	uint64_t cursor = 0u;
	uint32_t index;
	for (index = 0u; index < reader->count; index++) {
		SparkStatus status;
		if (CubinPlaced(&reader->sections[index]) == 0u) {
			continue;
		}
		status = CubinPlaceSection(reader, &reader->sections[index], &cursor);
		if (status != SPARK_STATUS_OK) {
			SPARK_FAIL(status);
		}
	}
	cubin->image_bytes = cursor;
	cubin->image = cubin_alloc_image(cursor);
	if (cubin->image == 0) {
		CUBIN_REFUSE(SPARK_STATUS_CAPACITY_EXCEEDED, reader, "out of host memory for the kernel image");
	}
	for (index = 0u; index < reader->count; index++) {
		const CubinSection *sec = &reader->sections[index];
		if (sec->loaded != 0u && sec->type == ELF_SECTION_PROGBITS) {
			memcpy(cubin->image + sec->placed, reader->blob + sec->offset, (size_t)sec->bytes);
		}
	}
	return SPARK_STATUS_OK;
}

static SparkStatus CubinNextRecord(
	const CubinReader *reader,
	const CubinSection *section,
	uint64_t *cursor,
	CubinRecord *record)
{
	const uint8_t *at = reader->blob + section->offset + *cursor;
	if (section->bytes - *cursor < 4u) {
		CUBIN_REFUSE(SPARK_STATUS_PARSE_ERROR, reader, "an attribute record is cut short");
	}
	record->format = at[0];
	record->attribute = at[1];
	record->bytes = (uint32_t)CubinRead(at + 2u, 2u);
	record->data = at + 4u;
	if (record->format != INFO_FORMAT_VALUE) {
		*cursor += 4u;
		return SPARK_STATUS_OK;
	}
	if (section->bytes - *cursor - 4u < record->bytes) {
		CUBIN_REFUSE(SPARK_STATUS_PARSE_ERROR, reader, "an attribute value runs past its section");
	}
	*cursor += 4u + record->bytes;
	return SPARK_STATUS_OK;
}

static const CubinSection *CubinFind(const CubinReader *reader, const char *prefix, const char *name)
{
	const size_t length = strlen(prefix);
	uint32_t index;
	for (index = 0u; index < reader->count; index++) {
		const char *label = reader->sections[index].label;
		if (strncmp(label, prefix, length) == 0 && strcmp(label + length, name) == 0) {
			return &reader->sections[index];
		}
	}
	return 0;
}

static SparkStatus CubinParameterBank(
	const CubinReader *reader,
	const CubinSection *info,
	uint32_t *offset,
	uint32_t *found)
{
	uint64_t cursor = 0u;
	CubinRecord record = {0u, 0u, 0u, 0};
	*found = 0u;
	while (cursor < info->bytes) {
		const SparkStatus status = CubinNextRecord(reader, info, &cursor, &record);
		if (status != SPARK_STATUS_OK) {
			SPARK_FAIL(status);
		}
		if (record.format != INFO_FORMAT_VALUE || record.attribute != INFO_PARAMETER_BANK) {
			continue;
		}
		if (record.bytes < 6u || *found != 0u) {
			CUBIN_REFUSE(SPARK_STATUS_PARSE_ERROR, reader,
				"a kernel's parameter bank record is short or repeated");
		}
		*offset = (uint32_t)CubinRead(record.data + 4u, 2u);
		*found = 1u;
	}
	return SPARK_STATUS_OK;
}

static uint32_t CubinBankIndex(const char *label, const char **suffix)
{
	const char *digits = label + strlen(".nv.constant");
	uint32_t value = 0u;
	if (strncmp(label, ".nv.constant", strlen(".nv.constant")) != 0 ||
		*digits < '0' || *digits > '9') {
		return UINT32_MAX;
	}
	while (*digits >= '0' && *digits <= '9' && value < 1000u) {
		value = value * 10u + (uint32_t)(*digits++ - '0');
	}
	if (*digits != '\0' && *digits != '.') {
		return UINT32_MAX;
	}
	*suffix = *digits == '.' ? digits + 1 : 0;
	return value;
}

static SparkStatus CubinBanks(const CubinReader *reader, SparkNvrmCubinKernel *kernel)
{
	uint32_t index;
	for (index = 0u; index < reader->count; index++) {
		const CubinSection *section = &reader->sections[index];
		const char *suffix = 0;
		const uint32_t bank = CubinBankIndex(section->label, &suffix);
		if (bank == UINT32_MAX || (suffix != 0 && strcmp(suffix, kernel->symbol) != 0)) {
			continue;
		}
		if (bank >= SPARK_NVRM_CUBIN_BANKS) {
			CUBIN_REFUSE(SPARK_STATUS_UNSUPPORTED, reader,
				"a constant bank index is beyond the launch descriptor's banks");
		}
		if (section->loaded == 0u || section->type != ELF_SECTION_PROGBITS) {
			CUBIN_REFUSE(SPARK_STATUS_PARSE_ERROR, reader, "a constant bank is not a loaded section");
		}
		if (section->bytes > CUBIN_BANK_MAX_BYTES) {
			CUBIN_REFUSE(SPARK_STATUS_PARSE_ERROR, reader, "a constant bank exceeds 64 KiB");
		}
		if (kernel->bank[bank].present != 0u && suffix == 0) {
			continue;
		}
		kernel->bank[bank].image_offset = section->placed;
		kernel->bank[bank].bytes = section->bytes;
		kernel->bank[bank].present = 1u;
	}
	return SPARK_STATUS_OK;
}

static SparkStatus CubinKernel(
	const CubinReader *reader,
	const char *name,
	uint32_t parameter_offset,
	uint32_t has_parameters,
	SparkNvrmCubinKernel *kernel)
{
	const CubinSection *text = CubinFind(reader, ".text.", name);
	const CubinSection *shared = CubinFind(reader, ".nv.shared.", name);
	SparkStatus status;
	kernel->symbol = name;
	if (text == 0 || text->loaded == 0u) {
		CUBIN_REFUSE(SPARK_STATUS_PARSE_ERROR, reader, "a kernel has no loaded code section");
	}
	if (shared != 0 && shared->type != ELF_SECTION_NOBITS) {
		CUBIN_REFUSE(SPARK_STATUS_PARSE_ERROR, reader, "a kernel's shared memory section carries data");
	}
	if (shared != 0 && shared->bytes > UINT32_MAX) {
		CUBIN_REFUSE(SPARK_STATUS_PARSE_ERROR, reader, "a kernel's shared memory section exceeds 4 GiB");
	}
	kernel->code_offset = text->placed;
	kernel->code_bytes = text->bytes;
	kernel->shared_bytes = shared != 0 ? (uint32_t)shared->bytes : 0u;
	kernel->registers = UINT32_MAX;
	kernel->stack_bytes = UINT32_MAX;
	status = CubinBanks(reader, kernel);
	if (status != SPARK_STATUS_OK) {
		SPARK_FAIL(status);
	}
	if (kernel->bank[0].present == 0u) {
		CUBIN_REFUSE(SPARK_STATUS_PARSE_ERROR, reader, "a kernel has no constant bank 0");
	}
	if (kernel->bank[0].bytes > UINT32_MAX) {
		CUBIN_REFUSE(SPARK_STATUS_PARSE_ERROR, reader, "a kernel's constant bank 0 exceeds 4 GiB");
	}
	if (has_parameters == 0u) {
		parameter_offset = (uint32_t)kernel->bank[0].bytes;
	}
	if (parameter_offset > kernel->bank[0].bytes) {
		CUBIN_REFUSE(SPARK_STATUS_PARSE_ERROR, reader,
			"a kernel's parameters lie outside its constant bank 0");
	}
	kernel->parameter_offset = parameter_offset;
	kernel->parameter_bytes = (uint32_t)(kernel->bank[0].bytes - parameter_offset);
	return SPARK_STATUS_OK;
}

static SparkStatus CubinKernels(const CubinReader *reader, SparkNvrmCubin *cubin)
{
	const size_t prefix = strlen(".nv.info.");
	uint32_t index;
	uint32_t found;
	uint32_t offset = 0u;
	cubin->kernels = cubin_alloc_kernels(reader->count);
	if (cubin->kernels == 0) {
		CUBIN_REFUSE(SPARK_STATUS_CAPACITY_EXCEEDED, reader, "out of host memory for the kernel table");
	}
	for (index = 0u; index < reader->count; index++) {
		const CubinSection *section = &reader->sections[index];
		SparkStatus status;
		if (strncmp(section->label, ".nv.info.", prefix) != 0 || section->label[prefix] == '\0') {
			continue;
		}
		if (section->type == ELF_SECTION_NOBITS) {
			CUBIN_REFUSE(SPARK_STATUS_PARSE_ERROR, reader, "a kernel attribute section carries no data");
		}
		status = CubinParameterBank(reader, section, &offset, &found);
		if (status == SPARK_STATUS_OK &&
			(found != 0u || CubinFind(reader, ".text.", section->label + prefix) != 0)) {
			status = CubinKernel(
				reader, section->label + prefix, offset, found,
				&cubin->kernels[cubin->kernel_count++]);
		}
		if (status != SPARK_STATUS_OK) {
			SPARK_FAIL(status);
		}
	}
	if (cubin->kernel_count == 0u) {
		CUBIN_REFUSE(SPARK_STATUS_NOT_FOUND, reader, "the image holds no kernel");
	}
	return SPARK_STATUS_OK;
}

static SparkNvrmCubinKernel *CubinKernelForSymbol(
	const CubinReader *reader,
	SparkNvrmCubin *cubin,
	uint64_t symbol)
{
	const uint8_t *entry;
	const char *name;
	uint32_t index;
	if (symbol >= reader->symbol_count) {
		return 0;
	}
	entry = reader->blob + reader->symbols->offset + symbol * ELF_SYMBOL_BYTES;
	name = CubinString(reader, reader->symbol_names, CubinRead(entry, 4u));
	for (index = 0u; name != 0 && index < cubin->kernel_count; index++) {
		if (cubin->kernels[index].symbol != 0 && strcmp(cubin->kernels[index].symbol, name) == 0) {
			return &cubin->kernels[index];
		}
	}
	return 0;
}

static SparkStatus CubinApplyFunctionRecord(
	const CubinReader *reader,
	SparkNvrmCubin *cubin,
	const CubinRecord *record)
{
	SparkNvrmCubinKernel *kernel;
	uint32_t *field;
	if (record->format != INFO_FORMAT_VALUE ||
		(record->attribute != INFO_REGISTER_COUNT && record->attribute != INFO_MINIMUM_STACK)) {
		return SPARK_STATUS_OK;
	}
	if (record->bytes != 8u) {
		CUBIN_REFUSE(SPARK_STATUS_PARSE_ERROR, reader,
			"a function attribute record is not a symbol and a value");
	}
	kernel = CubinKernelForSymbol(reader, cubin, CubinRead(record->data, 4u));
	if (kernel == 0) {
		return SPARK_STATUS_OK;
	}
	field = record->attribute == INFO_REGISTER_COUNT ? &kernel->registers : &kernel->stack_bytes;
	if (*field != UINT32_MAX) {
		CUBIN_REFUSE(SPARK_STATUS_PARSE_ERROR, reader,
			"a kernel's register count or stack size is recorded twice");
	}
	*field = (uint32_t)CubinRead(record->data + 4u, 4u);
	return SPARK_STATUS_OK;
}

static SparkStatus CubinFunctionRecords(const CubinReader *reader, SparkNvrmCubin *cubin)
{
	const CubinSection *info = CubinFind(reader, ".nv.info", "");
	uint64_t cursor = 0u;
	CubinRecord record = {0u, 0u, 0u, 0};
	uint32_t index;
	if (info == 0 || info->type == ELF_SECTION_NOBITS) {
		CUBIN_REFUSE(SPARK_STATUS_PARSE_ERROR, reader, "the image has no function attribute section");
	}
	while (cursor < info->bytes) {
		SparkStatus status = CubinNextRecord(reader, info, &cursor, &record);
		if (status == SPARK_STATUS_OK) {
			status = CubinApplyFunctionRecord(reader, cubin, &record);
		}
		if (status != SPARK_STATUS_OK) {
			SPARK_FAIL(status);
		}
	}
	for (index = 0u; index < cubin->kernel_count; index++) {
		if (cubin->kernels[index].registers == UINT32_MAX ||
			cubin->kernels[index].stack_bytes == UINT32_MAX) {
			CUBIN_REFUSE(SPARK_STATUS_PARSE_ERROR, reader,
				"a kernel has no register count or no stack size record");
		}
	}
	return SPARK_STATUS_OK;
}

static SparkStatus CubinOutsideSymbol(const CubinReader *reader, const char *name)
{
	char text[128];
	const size_t prefix_len = sizeof(CUBIN_DRIVER_CALL_PREFIX) - 1u;
	if (name != 0 && strncmp(name, CUBIN_DRIVER_CALL_PREFIX, prefix_len) == 0) {
		snprintf(text, sizeof(text),
			"%.48s is a CUDA driver routine; give cp.async.bulk loads a .shared::cta destination",
			name);
	} else if (name != 0 && strcmp(name, "vprintf") == 0) {
		snprintf(text, sizeof(text),
			"vprintf is the CUDA driver's device printf; report through an error record instead");
	} else {
		const char *display = (name != 0 && name[0] != '\0') ? name : "a nameless symbol";
		snprintf(text, sizeof(text),
			"a relocation names %.48s, a symbol outside the loaded sections", display);
	}
	CUBIN_REFUSE(SPARK_STATUS_UNSUPPORTED, reader, text);
}

static SparkStatus CubinResolveTarget(
	const CubinReader *reader,
	const CubinSection *defined_sec,
	uint64_t sym_off,
	int64_t addend,
	uint64_t *resolved_out)
{
	uint64_t sym_addr = 0u;
	uint64_t resolved = 0u;
	if (sym_off > defined_sec->bytes ||
		__builtin_add_overflow(defined_sec->placed, sym_off, &sym_addr)) {
		CUBIN_REFUSE(SPARK_STATUS_PARSE_ERROR, reader, "a relocation symbol offset lies outside its section");
	}
	if (addend >= 0) {
		if (__builtin_add_overflow(sym_addr, (uint64_t)addend, &resolved)) {
			CUBIN_REFUSE(SPARK_STATUS_PARSE_ERROR, reader, "a relocation addend overflows the image");
		}
	} else {
		const uint64_t sub = (uint64_t)(-(addend + 1)) + 1u;
		if (sub > sym_addr) {
			CUBIN_REFUSE(SPARK_STATUS_PARSE_ERROR, reader, "a relocation addend underflows the image");
		}
		resolved = sym_addr - sub;
	}
	*resolved_out = resolved;
	return SPARK_STATUS_OK;
}

static SparkStatus CubinRelocation(
	const CubinReader *reader,
	const CubinSection *table,
	const CubinSection *target,
	uint64_t entry,
	SparkNvrmCubin *cubin)
{
	SparkNvrmCubinRelocation *relocation = &cubin->relocations[cubin->relocation_count];
	const uint8_t *at = reader->blob + table->offset + entry * table->entry_bytes;
	const uint64_t offset = CubinRead(at, 8u);
	const uint64_t information = CubinRead(at + 8u, 8u);
	const uint64_t symbol = information >> 32;
	const uint32_t type = (uint32_t)(information & 0xffffffffu);
	const int64_t addend = table->type == ELF_SECTION_RELA ? (int64_t)CubinRead(at + 16u, 8u) : 0;
	const int32_t is_hl32 = (type == RELOCATION_LOW32 || type == RELOCATION_HIGH32) ? 1 : 0;
	const uint8_t *symbol_at;
	uint32_t defined;
	SparkStatus status;
	if (symbol >= reader->symbol_count) {
		CUBIN_REFUSE(SPARK_STATUS_PARSE_ERROR, reader, "a relocation names a symbol beyond the symbol table");
	}
	symbol_at = reader->blob + reader->symbols->offset + symbol * ELF_SYMBOL_BYTES;
	defined = (uint32_t)CubinRead(symbol_at + 6u, 2u);
	if (defined == 0u || defined >= reader->count || reader->sections[defined].loaded == 0u) {
		const char *sym_name = CubinString(reader, reader->symbol_names, CubinRead(symbol_at, 4u));
		return CubinOutsideSymbol(reader, sym_name);
	}
	status = CubinResolveTarget(
		reader, &reader->sections[defined], CubinRead(symbol_at + 8u, 8u), addend, &relocation->target);
	if (status != SPARK_STATUS_OK) {
		SPARK_FAIL(status);
	}
	if (relocation->target > cubin->image_bytes) {
		CUBIN_REFUSE(SPARK_STATUS_PARSE_ERROR, reader, "a relocation target lies outside the image");
	}
	if (type == RELOCATION_ADDRESS64 && offset <= target->bytes && target->bytes - offset >= 8u) {
		relocation->kind = SPARK_NVRM_RELOCATION_ADDRESS64;
		relocation->image_offset = target->placed + offset;
		return SPARK_STATUS_OK;
	}
	if (is_hl32 != 0 && offset <= target->bytes &&
		target->bytes - offset >= RELOCATION_FIELD_OFFSET + 4u) {
		relocation->kind = type == RELOCATION_LOW32
			? SPARK_NVRM_RELOCATION_ADDRESS_LOW32 : SPARK_NVRM_RELOCATION_ADDRESS_HIGH32;
		relocation->image_offset = target->placed + offset + RELOCATION_FIELD_OFFSET;
		return SPARK_STATUS_OK;
	}
	{
		char text[96];
		snprintf(text, sizeof(text),
			"relocation type %#x at offset 0x%" PRIx64 " is unknown or out of its section",
			type, offset);
		CUBIN_REFUSE(SPARK_STATUS_UNSUPPORTED, reader, text);
	}
}

static SparkStatus CubinCountRelocations(const CubinReader *reader, uint64_t *total_out)
{
	uint64_t total = 0u;
	uint32_t index;
	for (index = 0u; index < reader->count; index++) {
		const CubinSection *table = &reader->sections[index];
		const uint64_t width = table->type == ELF_SECTION_RELA ? ELF_RELA_BYTES : ELF_REL_BYTES;
		if (table->type != ELF_SECTION_REL && table->type != ELF_SECTION_RELA) {
			continue;
		}
		if (table->entry_bytes != width || table->bytes % width != 0u || table->info >= reader->count) {
			CUBIN_REFUSE(SPARK_STATUS_PARSE_ERROR, reader,
				"a relocation table has the wrong entry size or no target");
		}
		if (reader->sections[table->info].loaded != 0u) {
			const uint64_t count = table->bytes / width;
			if (count > UINT32_MAX - total) {
				CUBIN_REFUSE(SPARK_STATUS_CAPACITY_EXCEEDED, reader,
					"the relocation count exceeds 32-bit limits");
			}
			total += count;
		}
	}
	*total_out = total;
	return SPARK_STATUS_OK;
}

static SparkStatus CubinRelocations(const CubinReader *reader, SparkNvrmCubin *cubin)
{
	uint64_t total = 0u;
	uint64_t entry;
	uint32_t index;
	SparkStatus status = CubinCountRelocations(reader, &total);
	if (status != SPARK_STATUS_OK) {
		SPARK_FAIL(status);
	}
	cubin->relocations = cubin_alloc_relocations(total);
	if (cubin->relocations == 0) {
		CUBIN_REFUSE(SPARK_STATUS_CAPACITY_EXCEEDED, reader, "out of host memory for the relocation table");
	}
	for (index = 0u; index < reader->count; index++) {
		const CubinSection *table = &reader->sections[index];
		const CubinSection *target;
		if (table->type != ELF_SECTION_REL && table->type != ELF_SECTION_RELA) {
			continue;
		}
		target = &reader->sections[table->info];
		if (target->loaded == 0u) {
			continue;
		}
		for (entry = 0u; entry < table->bytes / table->entry_bytes; entry++) {
			status = CubinRelocation(reader, table, target, entry, cubin);
			if (status != SPARK_STATUS_OK) {
				SPARK_FAIL(status);
			}
			cubin->relocation_count++;
		}
	}
	return SPARK_STATUS_OK;
}

static SparkStatus CubinShortNames(const CubinReader *reader, SparkNvrmCubin *cubin)
{
	uint32_t index;
	uint32_t other;
	for (index = 0u; index < cubin->kernel_count; index++) {
		SparkNvrmShortName(cubin->kernels[index].symbol, cubin->kernels[index].name);
		for (other = 0u; other < index; other++) {
			if (strcmp(cubin->kernels[other].name, cubin->kernels[index].name) == 0) {
				CUBIN_REFUSE(SPARK_STATUS_PARSE_ERROR, reader,
					"two kernels of the image share one short name");
			}
		}
	}
	for (index = 0u; index < cubin->kernel_count; index++) {
		cubin->kernels[index].symbol = 0;
	}
	return SPARK_STATUS_OK;
}

SparkStatus SparkNvrmCubinParse(const uint8_t *blob, uint64_t bytes, const char *owner, SparkNvrmCubin *cubin)
{
	CubinReader reader;
	SparkStatus status;
	memset(&reader, 0, sizeof(reader));
	reader.blob = blob;
	reader.bytes = bytes;
	reader.owner = owner;
	if (cubin == 0 || (blob == 0 && bytes != 0u)) {
		CUBIN_REFUSE(SPARK_STATUS_INVALID_ARGUMENT, &reader, "needs an image and an output");
	}
	memset(cubin, 0, sizeof(*cubin));
	status = CubinSections(&reader);
	if (status == SPARK_STATUS_OK) {
		status = CubinSymbols(&reader);
	}
	if (status == SPARK_STATUS_OK) {
		status = CubinLayout(&reader, cubin);
	}
	if (status == SPARK_STATUS_OK) {
		status = CubinKernels(&reader, cubin);
	}
	if (status == SPARK_STATUS_OK) {
		status = CubinFunctionRecords(&reader, cubin);
	}
	if (status == SPARK_STATUS_OK) {
		status = CubinRelocations(&reader, cubin);
	}
	if (status == SPARK_STATUS_OK) {
		status = CubinShortNames(&reader, cubin);
	}
	cubin_free_reader(&reader);
	if (status != SPARK_STATUS_OK) {
		SparkNvrmCubinRelease(cubin);
		SPARK_FAIL(status);
	}
	return SPARK_STATUS_OK;
}

const SparkNvrmCubinKernel *SparkNvrmCubinKernelNamed(const SparkNvrmCubin *cubin, const char *name)
{
	char short_name[SPARK_NVRM_SHORT_NAME_BYTES];
	uint32_t index;
	if (cubin == 0 || name == 0) {
		return 0;
	}
	SparkNvrmShortName(name, short_name);
	for (index = 0u; index < cubin->kernel_count; index++) {
		if (strcmp(cubin->kernels[index].name, short_name) == 0) {
			return &cubin->kernels[index];
		}
	}
	return 0;
}

SparkStatus SparkNvrmCubinRelocate(const SparkNvrmCubin *cubin, uint64_t base, uint8_t *image, const char *owner)
{
	uint32_t index;
	if (cubin == 0 || image == 0) {
		const SparkStatus status = SparkDeviceRecordError(
			SPARK_STATUS_INVALID_ARGUMENT, "library_load", owner, 0,
			"needs a parsed image and a destination");
		SPARK_FAIL(status);
	}
	for (index = 0u; index < cubin->relocation_count; index++) {
		const SparkNvrmCubinRelocation *relocation = &cubin->relocations[index];
		const uint64_t address = base + relocation->target;
		if (relocation->kind == SPARK_NVRM_RELOCATION_ADDRESS64) {
			CubinWrite(image + relocation->image_offset, address, 8u);
		} else {
			const uint64_t part = relocation->kind == SPARK_NVRM_RELOCATION_ADDRESS_LOW32
				? (address & 0xffffffffu) : (address >> 32);
			CubinWrite(image + relocation->image_offset, part, 4u);
		}
	}
	return SPARK_STATUS_OK;
}

void SparkNvrmCubinRelease(SparkNvrmCubin *cubin)
{
	if (cubin == 0) {
		return;
	}
	cubin_free_buffers(cubin);
	memset(cubin, 0, sizeof(*cubin));
}
